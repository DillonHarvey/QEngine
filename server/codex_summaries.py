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
        self.foreground_changed = asyncio.Event()
        self.quiet_s = 0.75

    def notify_foreground(self):
        """Interrupt optional background inference when foreground work arrives."""
        self.foreground_changed.set()
        self.foreground_changed = asyncio.Event()

    def submit(self, rid, owner, work):
        if self.closed or len(self.tasks) >= 16:
            self.metrics.add(summary_jobs_dropped=1)
            return
        self.metrics.add(summary_jobs_queued=1)
        deadline = time.monotonic() + 60

        async def run():
            try:
                async with self.seat:
                    idle_since = None
                    observed = self.foreground_changed
                    while time.monotonic() < deadline:
                        stats = self.metrics.snapshot()
                        if (stats["active_requests"] or stats.get("websocket_active_warmups", 0)
                                or stats.get("active_compactions", 0)
                                or observed is not self.foreground_changed):
                            idle_since = None
                            observed = self.foreground_changed
                        else:
                            idle_since = idle_since or time.monotonic()
                            if time.monotonic() - idle_since >= self.quiet_s:
                                break
                        await asyncio.sleep(.1)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.metrics.add(summary_jobs_dropped=1)
                        return
                    # A tool may finish while the background job is decoding.
                    # Cancel rather than stealing a decode slot from its next turn.
                    self.metrics.add(summary_jobs_started=1)
                    work_task = asyncio.create_task(work())
                    wake = asyncio.create_task(self.foreground_changed.wait())
                    try:
                        done, _ = await asyncio.wait((work_task, wake),
                            timeout=min(20, remaining), return_when=asyncio.FIRST_COMPLETED)
                        if work_task in done:
                            item = work_task.result()
                            if item:
                                self.results[rid] = (owner, item, time.monotonic() + 600)
                                self.results.move_to_end(rid)
                                while len(self.results) > 128:
                                    self.results.popitem(last=False)
                                self.metrics.add(summary_jobs_completed=1)
                            else:
                                self.metrics.add(summary_jobs_dropped=1)
                        else:
                            self.metrics.add(summary_jobs_dropped=1,
                                             summary_jobs_preempted=int(wake in done))
                    finally:
                        for task in (work_task, wake):
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(work_task, wake, return_exceptions=True)
            except Exception:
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
