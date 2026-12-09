"""Bounded auxiliary summaries; no late events on a completed Responses stream."""
import asyncio
from collections import OrderedDict
import os
import time
import uuid


def summary_mode(body):
    options = body.get("reasoning") or {}
    return options.get("summary", options.get("generate_summary", "auto"))


def tool_progress(calls):
    # Never expose raw private reasoning or claim tools have already executed.
    names = list(dict.fromkeys(c.get("function", {}).get("name", "tool") for c in calls))
    names = [str(name)[:100] for name in names[:8]]
    count = len(calls)
    text = "Prepared " + str(count) + (" tool call" if count == 1 else " tool calls")
    if names:
        text += " (" + ", ".join(names) + ")"
    return {"id": "rs_" + uuid.uuid4().hex, "type": "reasoning",
            "summary": [{"type": "summary_text", "text": text + "; awaiting tool results."}]}


class SummaryQueue:
    """Stored responses only. Ephemeral tool turns get a public action summary
    without retaining private reasoning or competing with their next request.
    """
    def __init__(self, metrics):
        self.metrics = metrics
        self.tasks = set()
        self.results = OrderedDict()
        self.seat = asyncio.Semaphore(1)
        self.closed = False

    def submit(self, rid, owner, work):
        if self.closed or len(self.tasks) >= 16:
            self.metrics.add(summary_jobs_dropped=1)
            return
        self.metrics.add(summary_jobs_queued=1)
        deadline = time.monotonic() + 60

        async def run():
            try:
                async with self.seat:
                    # Start optional inference only when foreground API requests
                    # have drained. It must not delay response.completed.
                    while self.metrics.snapshot()["active_requests"]:
                        if time.monotonic() >= deadline:
                            self.metrics.add(summary_jobs_dropped=1)
                            return
                        await asyncio.sleep(.25)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.metrics.add(summary_jobs_dropped=1)
                        return
                    item = await asyncio.wait_for(work(), timeout=min(20, remaining))
                    if item:
                        self.results[rid] = (owner, item, time.monotonic() + 600)
                        self.results.move_to_end(rid)
                        while len(self.results) > 128:
                            self.results.popitem(last=False)
                        self.metrics.add(summary_jobs_completed=1)
                    else:
                        self.metrics.add(summary_jobs_dropped=1)
            except (asyncio.TimeoutError, Exception):
                self.metrics.add(summary_jobs_dropped=1)

        task = asyncio.create_task(run())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def get(self, rid, owner):
        for key, (_, _, expires) in list(self.results.items()):
            if expires <= time.monotonic():
                self.results.pop(key, None)
        record = self.results.get(rid)
        if record is None or record[0] != owner:
            return None
        return record[1]

    async def close(self):
        self.closed = True
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.results.clear()


def async_tool_summaries_enabled():
    return os.environ.get("QE_CODEX_ASYNC_SUMMARIES", "1") != "0"
