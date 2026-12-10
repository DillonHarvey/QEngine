"""Benchmark real Codex CLI sessions, JS host, MCP calls and result replay.

Each CLI gets a disposable CODEX_HOME, synthetic workspace, and private fixture.
No production MCP servers, user configuration or session transcripts are copied.
Use an idle local server; HTTP/WS phases exercise the installed CLI, not a mock.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from codex_benchmark_workload import (COUNTERS, POOL_EVENTS, SESSION_COUNTERS, Sampler,
                                      deltas, get_json, latency, sum_workers)
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent/"server"))
from codex_profile import install_profile, local_base
from codex_benchmark_evidence import (summarize_audit, summarize_events, partial_events,
                                      read_partial_audit, EVIDENCE_LIMIT)

CLI_COUNTERS=COUNTERS+("native_js_calls","first_attempt_native_calls","bridge_calls",
                       "first_attempt_tool_call_slots","first_attempt_valid_native_tool_calls",
                       "discovery_calls","recovered_tool_turns")


def rollout_step_groups(home, thread):
    """Extract step groups without retaining call IDs or receipt text."""
    uuid.UUID(thread)
    paths=list((home/"sessions").rglob(f"rollout-*-{thread}.jsonl"))
    if len(paths)!=1:
        raise RuntimeError("Expected one disposable Codex rollout")
    groups={}
    order=[]
    output_types={"custom_tool_call_output","function_call_output","mcp_tool_call_output"}
    for line in paths[0].read_text(encoding="utf-8").splitlines():
        item=json.loads(line)
        if item.get("type")!="response_item":
            continue
        payload=item.get("payload",{})
        if payload.get("type") not in output_types:
            continue
        steps={int(n) for n in re.findall(r"QE_STEP_DONE\s+(\d+)",json.dumps(payload.get("output",payload.get("content",""))))}
        if not steps:
            continue
        cid=payload.get("call_id") or payload.get("id")
        if not cid:
            raise RuntimeError("Fixture result has no replay identity")
        if cid not in groups:
            groups[cid]=set()
            order.append(cid)
        groups[cid].update(steps)
    return [groups[k] for k in order]


def audit_rollout(home, thread, turns):
    """Require a distinct model tool-result item for every step, in order."""
    groups = rollout_step_groups(home, thread)
    if groups != [{i} for i in range(1, turns+1)]:
        raise RuntimeError("Fixture records were not replayed as distinct sequential tool results")
    return len(groups)


def run_cli_agent(base,catalog,codex,transport,agent,turns,tag,args,root,barrier=None):
    path=Path(root)/("agent-"+str(agent))
    home,workspace=path/"home",path/"workspace"
    rows=[]
    audit=path/"audit.jsonl"
    run=None
    stage="setup"
    started=time.perf_counter()
    try:
        workspace.mkdir(parents=True)
        home.mkdir()
        receipts=[secrets.token_hex(4) for _ in range(turns+1)]
        fixture=path/"fixture.json"
        fixture.write_text(json.dumps({"receipts":receipts,"result_bytes":args.result_bytes}),encoding="utf-8")
        (workspace/"AGENTS.md").write_text("QEngine workload "+tag+"\n"
            +"Workspace reference cache data. "*args.context_words
            +"\nOnly use the read-only benchmark fixture for this task. Do not use shell, network, file edits, subagents, or other tools. "
             "Use exactly one fixture call per JavaScript cell, print its complete result with text(), and wait for the next model turn. Never loop or batch fixture calls.\n",
            encoding="utf-8")
        selected=dict(catalog,supports_websockets=transport=="ws")
        primary,_=install_profile(selected,home,base)
        model=args.model or primary["slug"]
        prompt=(f"Read exactly {turns} records in order using the QEngine benchmark MCP read_step tool. "
                f"Start at step 1 with receipt {receipts[0]}. Discover the fixture if needed. "
                "Call it exactly once per model response/JavaScript cell; print the complete tool result using text(). "
                "Wait until you receive that result before generating the next call. "
                "Use its QE_NEXT_STEP and QE_NEXT_RECEIPT. Do not run a loop or batch multiple calls in a cell. "
                "After QE_REMAINING is 0, return only the exact value after QE_FINAL.")
        overrides={"model":model,"model_reasoning_effort":args.effort,
                   "model_reasoning_summary":args.summary,"approval_policy":"never",
                   "model_providers.qengine_local.supports_websockets":transport=="ws",
                   "mcp_servers.qe_bench.command":sys.executable,
                   "mcp_servers.qe_bench.args":[str(HERE/"codex_workload_mcp.py"),str(fixture),str(audit)]}
        flags=[arg for key,value in overrides.items() for arg in ("-c",key+"="+json.dumps(value))]
        if barrier is not None:
            barrier.wait(timeout=60)
        started=time.perf_counter()
        stage="client_run"
        run=subprocess.run([codex,"exec","--profile","qwen","--sandbox","read-only",
                            "--skip-git-repo-check","--json",*flags,"-"],
                           input=prompt,cwd=workspace,env=dict(os.environ,CODEX_HOME=str(home)),
                           capture_output=True,text=True,encoding="utf-8",errors="replace",
                           timeout=args.timeout)
        stage="fixture_audit_read"
        rows=[json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()] if audit.exists() else []
        stage="client_exit"
        if run.returncode:
            raise RuntimeError("Codex exit "+str(run.returncode))
        stage="client_events"
        events=[json.loads(line) for line in run.stdout.splitlines() if line.strip()]
        if not events or events[-1].get("type")!="turn.completed" or any(e.get("type") in ("error","turn.failed") for e in events):
            raise RuntimeError("Codex did not complete its turn")
        thread=next((e["thread_id"] for e in events if e.get("type")=="thread.started"),None)
        if not thread:
            raise RuntimeError("No Codex thread identity")
        stage="fixture_sequence"
        if [r["step"] for r in rows]!=list(range(1,turns+1)) or not all(r["accepted"] for r in rows):
            raise RuntimeError("Wrong, missing or duplicate fixture calls")
        stage="final_receipt"
        answers=[e["item"]["text"] for e in events if e.get("type")=="item.completed"
                 and e.get("item",{}).get("type")=="agent_message"]
        if not answers or answers[-1].strip()!="QENGINE_DONE_"+receipts[-1]:
            raise RuntimeError("Final receipt mismatch")
        stage="rollout_replay"
        replayed=audit_rollout(home,thread,turns)
        gaps=[(b["time_ns"]-a["time_ns"])/1e9 for a,b in zip(rows,rows[1:])]
        return {"agent":agent,"passed":True,"fixture_calls":len(rows),"replayed_tool_results":replayed,
                "elapsed_s":time.perf_counter()-started,"tool_gaps_s":gaps,
                "usage":events[-1].get("usage",{})}
    except Exception as ex:
        if barrier is not None:
            try: barrier.abort()
            except Exception: pass
        # Preserve only numeric/allowlisted evidence before the disposable
        # directory is cleaned. The original pass criteria are unchanged.
        recovered_rows, malformed_audit = read_partial_audit(audit)
        rows = recovered_rows if recovered_rows else rows
        trace = summarize_audit(rows, turns)
        events, malformed_events = partial_events(run.stdout if run is not None else getattr(ex, "stdout", None))
        event_summary = summarize_events(events)
        evidence = {"fixture_audit": trace, "malformed_audit_lines": malformed_audit,
                    "client_events": event_summary, "malformed_event_lines": malformed_events}
        thread = next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None)
        if isinstance(thread, str):
            try:
                groups = rollout_step_groups(home, thread)
                def bounded_steps(group):
                    return sorted(i for i in group if 0 <= i <= 2147483647)[:EVIDENCE_LIMIT]
                evidence["observed_replay_groups"] = len(groups)
                evidence["first_replay_steps"] = [bounded_steps(g) for g in groups[:EVIDENCE_LIMIT]]
                evidence["last_replay_steps"] = [bounded_steps(g) for g in groups[-EVIDENCE_LIMIT:]]
            except (RuntimeError, ValueError, OSError, TypeError, KeyError, RecursionError):
                evidence["rollout_diagnostics_unavailable"] = True
        return {"agent":agent,"passed":False,"fixture_calls":trace["accepted_calls"],
                "elapsed_s":time.perf_counter()-started,"failure_stage":stage,
                "client_exit":run.returncode if run is not None else None,
                "usage":event_summary["usage"],"failure_evidence":evidence,
                "error":str(ex) if isinstance(ex,RuntimeError) else type(ex).__name__}


def run_cli_phase(base,catalog,codex,transport,concurrency,turns,args,name):
    before=get_json(base+"/codex/diagnostics")
    perf_before=get_json(base+"/codex/performance")
    if before.get("active_requests") or sum_workers(perf_before).get("decoding",0) or sum_workers(perf_before).get("queued",0):
        raise RuntimeError("Run CLI benchmark on an idle local server")
    tag=uuid.uuid4().hex
    barrier=threading.Barrier(concurrency)
    temp=tempfile.TemporaryDirectory(prefix="qe-cli-bench-")
    try:
        started=time.perf_counter()
        with Sampler(base,args.sample_interval) as sampler:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures=[pool.submit(run_cli_agent,base,catalog,codex,transport,i+1,turns,tag,args,temp.name,barrier)
                         for i in range(concurrency)]
                results=[f.result() for f in as_completed(futures)]
            elapsed=time.perf_counter()-started
        after=get_json(base+"/codex/diagnostics")
        perf_after=get_json(base+"/codex/performance")
    finally:
        # Windows Codex may briefly leave its isolated plugin process alive.
        for attempt in range(50):
            try:
                temp.cleanup()
                break
            except OSError:
                if attempt==49: raise
                time.sleep(.2)
    d=deltas(before,after,CLI_COUNTERS)
    sessions=deltas(sum_workers(perf_before,"session"),sum_workers(perf_after,"session"),SESSION_COUNTERS)
    events=deltas(sum_workers(perf_before,"engine_events"),sum_workers(perf_after,"engine_events"),POOL_EVENTS)
    observed=sum(r["fixture_calls"] for r in results)
    replayed=sum(r.get("replayed_tool_results",0) for r in results)
    gaps=[gap for r in results for gap in r.get("tool_gaps_s",[])]
    stable=(before.get("instance_id")==after.get("instance_id")
            and perf_before["replicas_reporting"]==perf_before["replicas_expected"]
            and perf_after["replicas_reporting"]==perf_after["replicas_expected"])
    passed=(all(r["passed"] for r in results) and observed==replayed==concurrency*turns
            and stable and sampler.count>0 and not sampler.errors
            and d.get("native_js_calls",0)>=concurrency*turns
            and not any(d.get(k,0) for k in ("failed_responses","incomplete_responses","stream_failures","websocket_errors")))
    if transport=="ws":
        passed=passed and d.get("websocket_continuations",0)>=concurrency*turns
    else:
        passed=passed and d.get("websocket_requests",0)==0
    return {"workload":name,"transport":transport,"agents":concurrency,"tool_calls_per_agent":turns,
            "passed":passed,"elapsed_s":elapsed,"fixture_calls":observed,"replayed_tool_results":replayed,
            "successful_sessions":sum(r["passed"] for r in results),
            "failed_sessions":sum(not r["passed"] for r in results),
            "expected_fixture_calls":concurrency*turns,
            "rejected_fixture_calls":sum(r.get("failure_evidence",{}).get("fixture_audit",{}).get("rejected_calls",0) for r in results),
            "verified_fixture_calls_per_wall_s":replayed/max(elapsed,1e-6),
            "inter_tool_latency":latency(gaps),"tool_calls_per_wall_s":observed/max(elapsed,1e-6),
            "physical_main_generated_tokens_per_wall_s":d.get("generated_tokens",0)/max(elapsed,1e-6),
            "scheduler_step_tokens_per_wall_s":sessions.get("gen_tokens",0)/max(elapsed,1e-6),
            "diagnostics_delta":d,"scheduler_delta":sessions,"pool_event_delta":events,
            "sample_count":sampler.count,"sample_errors":sampler.errors,"sampled_peaks":sampler.peaks,
            "sampled_worker_peaks":sampler.worker_peaks,
            "agents_detail":sorted(results,key=lambda r:r["agent"])}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8080/v1")
    p.add_argument("--model")
    p.add_argument("--codex",default="codex")
    p.add_argument("--mode",choices=("all","sustained","matrix"),default="all")
    p.add_argument("--agents",default="1,4,8,16")
    p.add_argument("--single-turns",type=int,default=50)
    p.add_argument("--turns",type=int,default=10)
    p.add_argument("--transports",default="http,ws")
    p.add_argument("--context-words",type=int,default=0)
    p.add_argument("--result-bytes",type=int,default=1024)
    p.add_argument("--effort",choices=("none","low","medium","high","xhigh","max"),default="none")
    p.add_argument("--summary",choices=("none","auto","concise","detailed"),default="none")
    p.add_argument("--timeout",type=float,default=1800,help="per CLI session timeout")
    p.add_argument("--sample-interval",type=float,default=.5)
    p.add_argument("--report",default="codex-benchmark-cli.json")
    args=p.parse_args(argv)
    try:
        agents=list(dict.fromkeys(int(v) for v in args.agents.split(",")))
        transports=list(dict.fromkeys(args.transports.split(",")))
        if not agents or min(agents)<1 or max(agents)>32 or not transports or set(transports)-{"http","ws"}:
            raise ValueError
    except ValueError:
        p.error("invalid agent counts or transports")
    if min(args.single_turns,args.turns)<1 or args.context_words<0 or args.result_bytes<0 or args.timeout<=0 or args.sample_interval<.1:
        p.error("invalid workload size or timing")
    base=local_base(args.base)
    codex=shutil.which(args.codex)
    if not codex:
        p.error("Codex CLI executable not found")
    version=subprocess.check_output([codex,"--version"],text=True).strip()
    catalog=get_json(base+"/codex/models")
    if "ws" in transports and not catalog.get("supports_websockets"):
        p.error("QEngine does not advertise WebSocket support")
    if not catalog.get("models"):
        p.error("No served Codex model")
    plan=[]
    if args.mode in ("all","sustained"):
        plan.extend(("sustained",t,1,args.single_turns) for t in transports)
    if args.mode in ("all","matrix"):
        for i,n in enumerate(agents):
            ordered=transports[i%len(transports):]+transports[:i%len(transports)]
            plan.extend(("matrix",t,n,args.turns) for t in ordered)
    report={"codex_version":version,"settings":vars(args),"phases":[],"passed":False,
            "note":"Independent real Codex CLI sessions, not child-agent spawning. Fixture audit and disposable rollout verify distinct sequential tool results. Inter-tool intervals include host overhead and model latency."}
    path=Path(args.report)
    for name,t,n,turns in plan:
        print(f"[cli] {name} {t}: {n} sessions x {turns} tool calls",flush=True)
        try:
            row=run_cli_phase(base,catalog,codex,t,n,turns,args,name)
        except Exception as ex:
            row={"workload":name,"transport":t,"agents":n,"passed":False,"error":type(ex).__name__}
        report["phases"].append(row)
        print(json.dumps({k:v for k,v in row.items() if k!="agents_detail"}),flush=True)
        path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    report["passed"]=all(r["passed"] for r in report["phases"])
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"passed":report["passed"],"report":str(path)}),flush=True)
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
