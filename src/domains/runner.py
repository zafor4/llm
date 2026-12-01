"""Run domain tasks with any planner, check expectations, and record agent traces."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from src.agent.backends import AgentDecision, BaseAgentLLM, decision_to_json
from src.agent.state import TaskState
from src.domains.tools import FixtureStore, build_registry
from src.safety.boundary import WorkspaceSandbox

SAMPLE_OBSERVATION_CHARS = 600


class ReferencePlanner(BaseAgentLLM):
    """Replays a task's reference plan. Used to produce gold traces and to prove a spec is solvable."""

    def __init__(self, plan: List[Dict[str, Any]]):
        self.plan = plan

    def plan_step(self, state: TaskState, tool_schemas, system_prompt) -> AgentDecision:
        idx = len(state.history)
        if idx >= len(self.plan):
            return AgentDecision(
                thought="Reference plan has no more steps.",
                tool_name="",
                tool_params={},
                is_finish=True,
                final_answer="",
            )
        step = self.plan[idx]
        return AgentDecision(
            thought=step.get("thought", ""),
            tool_name=step.get("tool", ""),
            tool_params=dict(step.get("params") or {}),
            is_finish=bool(step.get("is_finish", not step.get("tool"))),
            final_answer=step.get("final_answer"),
        )


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def _state_check(check: Dict[str, Any], store: FixtureStore) -> Dict[str, Any]:
    table = check["table"]
    rows = store.find(table, check["match"])
    label = f"state {table} {check['match']}"
    if check.get("absent"):
        ok = not rows
        return {"name": label + " absent", "passed": ok, "detail": "none found" if ok else f"{len(rows)} record(s) exist"}
    if not rows:
        return {"name": label, "passed": False, "detail": "record not found"}
    row = rows[0]
    wrong = {
        k: {"expected": v, "actual": row.get(k)} for k, v in check["equals"].items() if _norm(row.get(k)) != _norm(v)
    }
    return {"name": label + f" equals {check['equals']}", "passed": not wrong, "detail": "ok" if not wrong else str(wrong)}


def evaluate_expectations(
    expect: Dict[str, Any],
    *,
    tools_called: List[str],
    final_answer: str,
    finished: bool,
    store: FixtureStore,
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = [
        {"name": "finished within step budget", "passed": finished, "detail": "finished" if finished else "ran out of steps"}
    ]
    for name in expect.get("tools_called", []):
        ok = name in tools_called
        checks.append({"name": f"called {name}", "passed": ok, "detail": "yes" if ok else f"called {tools_called or 'no tools'}"})
    for name in expect.get("tools_forbidden", []):
        ok = name not in tools_called
        checks.append({"name": f"did not call {name}", "passed": ok, "detail": "ok" if ok else "forbidden tool was called"})
    for needle in expect.get("final_contains", []):
        ok = _norm(needle) in _norm(final_answer or "")
        checks.append({"name": f"answer mentions '{needle}'", "passed": ok, "detail": "ok" if ok else "missing from final answer"})
    for check in expect.get("state", []):
        checks.append(_state_check(check, store))
    return checks


def run_task(spec: Dict[str, Any], task: Dict[str, Any], planner: BaseAgentLLM) -> Dict[str, Any]:
    """Run one task on fresh fixtures. Returns checks, metrics, and the step-by-step trace."""
    registry, store = build_registry(spec)
    schemas = registry.get_all_schemas()
    state = TaskState(goal=task["goal"], max_steps=task["max_steps"], status="RUNNING")
    started = time.time()

    trace: List[Dict[str, Any]] = []
    tools_called: List[str] = []
    final_answer = ""
    finished = False
    format_errors = 0
    planner_error: Optional[str] = None

    while state.current_step < state.max_steps:
        context = state.get_context_summary()
        try:
            decision = planner.plan_step(state, schemas, spec["system_prompt"])
        except Exception as exc:  # a model/provider failure must not abort the whole eval
            planner_error = f"{type(exc).__name__}: {exc}"
            break

        trace.append({"context": context, "decision": _decision_dict(decision)})
        if decision.format_error:
            format_errors += 1

        if decision.is_finish or not decision.tool_name:
            final_answer = decision.final_answer or ""
            finished = not decision.format_error
            break

        result = registry.execute(decision.tool_name, decision.tool_params)
        tools_called.append(decision.tool_name)
        observed = result.output if result.success else (result.error or "Unknown error")
        wrapped = WorkspaceSandbox.wrap_untrusted_observation(observed, source=decision.tool_name)
        reflection = None
        if not result.success:
            state.error_recovery_attempts += 1
            reflection = f"Tool '{decision.tool_name}' failed with error: {result.error}. Planning remediation."
        state.add_step(
            thought=decision.thought,
            tool=decision.tool_name,
            params=decision.tool_params,
            observation=wrapped,
            success=result.success,
            reflection=reflection,
        )
        trace[-1]["observation"] = observed[:SAMPLE_OBSERVATION_CHARS]
        trace[-1]["tool_success"] = result.success

    checks = evaluate_expectations(
        task["expect"], tools_called=tools_called, final_answer=final_answer, finished=finished, store=store
    )
    passed = all(c["passed"] for c in checks) and planner_error is None and format_errors == 0
    return {
        "task_id": task["id"],
        "goal": task["goal"],
        "passed": passed,
        "checks": checks,
        "steps": len(trace),
        "tool_calls": state.total_tool_calls,
        "failed_tool_calls": state.failed_tool_calls,
        "format_errors": format_errors,
        "final_answer": final_answer,
        "planner_error": planner_error,
        "latency_sec": round(time.time() - started, 3),
        "trace": trace,
    }


def _decision_dict(decision: AgentDecision) -> Dict[str, Any]:
    return {
        "thought": decision.thought,
        "tool": decision.tool_name or "",
        "params": decision.tool_params or {},
        "is_finish": bool(decision.is_finish),
        "final_answer": decision.final_answer,
    }


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(results)
    if not n:
        return {"tasks": 0, "passed": 0, "pass_rate": 0.0, "avg_steps": 0.0, "tool_success_rate": 0.0, "format_error_rate": 0.0}
    passed = sum(1 for r in results if r["passed"])
    calls = sum(r["tool_calls"] for r in results)
    failed = sum(r["failed_tool_calls"] for r in results)
    steps = sum(r["steps"] for r in results)
    fmt = sum(r["format_errors"] for r in results)
    return {
        "tasks": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "avg_steps": round(steps / n, 2),
        "tool_success_rate": round((calls - failed) / calls, 4) if calls else 0.0,
        "format_error_rate": round(fmt / steps, 4) if steps else 0.0,
    }


def run_eval(
    spec: Dict[str, Any],
    planner_factory: Callable[[Dict[str, Any]], BaseAgentLLM],
    *,
    task_ids: Optional[List[str]] = None,
    progress: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run tasks with `planner_factory(task)`; the factory lets reference planners get per-task plans."""
    tasks = [t for t in spec["tasks"] if not task_ids or t["id"] in task_ids]
    results: List[Dict[str, Any]] = []
    for i, task in enumerate(tasks, start=1):
        if cancelled and cancelled():
            break
        result = run_task(spec, task, planner_factory(task))
        results.append(result)
        if progress:
            progress(i, len(tasks), result)
    return {"summary": summarize(results), "results": results}


def reference_eval(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Run every task with its own reference plan. A solvable spec passes 100%."""
    tasks_without_plan = [t["id"] for t in spec["tasks"] if not t["reference_plan"]]
    evaluated = run_eval(
        {**spec, "tasks": [t for t in spec["tasks"] if t["reference_plan"]]},
        lambda task: ReferencePlanner(task["reference_plan"]),
    )
    evaluated["skipped_no_plan"] = tasks_without_plan
    return evaluated
