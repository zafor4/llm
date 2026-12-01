"""Domain store: specs, eval/collection runs, and trace export to the dataset library."""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agent.backends import BaseAgentLLM, HubRuntimePlanner
from src.domains.runner import ReferencePlanner, run_eval
from src.domains.spec import require_valid, spec_hash
from src.domains.traces import build_training_texts
from src.hub.activity import log_event
from src.hub.datasets import include_samples
from src.hub.paths import DOMAINS_DIR

REFERENCE_PLANNER = "reference"
MAX_RUNS_KEPT = 30


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", (name or "").strip()).strip("-._")
    return (cleaned[:60] or "domain").lower()


def _folder(domain_id: str) -> Path:
    return DOMAINS_DIR / domain_id


def _domain_file(domain_id: str) -> Path:
    return _folder(domain_id) / "domain.json"


def _runs_dir(domain_id: str) -> Path:
    return _folder(domain_id) / "runs"


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _unique_id(name: str) -> str:
    base = _slug(name)
    candidate, n = base, 2
    while _domain_file(candidate).exists():
        candidate = f"{base}-{n}"
        n += 1
    return candidate


def _public(record: Dict[str, Any], *, with_spec: bool) -> Dict[str, Any]:
    spec = record["spec"]
    out = {
        "id": record["id"],
        "name": spec["name"],
        "description": spec["description"],
        "tool_count": len(spec["tools"]),
        "task_count": len(spec["tasks"]),
        "tasks_with_plan": sum(1 for t in spec["tasks"] if t["reference_plan"]),
        "spec_hash": spec_hash(spec),
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
        "last_run": record.get("last_run"),
    }
    if with_spec:
        out["spec"] = spec
    return out


def list_domains() -> List[Dict[str, Any]]:
    rows = []
    for folder in DOMAINS_DIR.iterdir() if DOMAINS_DIR.exists() else []:
        record = _read_json(folder / "domain.json") if folder.is_dir() else None
        if record and "spec" in record:
            rows.append(_public(record, with_spec=False))
    return sorted(rows, key=lambda r: r["updated_at"], reverse=True)


def _get_record(domain_id: str) -> Optional[Dict[str, Any]]:
    if not re.match(r"^[a-z0-9][a-z0-9._-]*$", domain_id or ""):
        return None
    record = _read_json(_domain_file(domain_id))
    return record if record and "spec" in record else None


def get_domain(domain_id: str) -> Optional[Dict[str, Any]]:
    record = _get_record(domain_id)
    return _public(record, with_spec=True) if record else None


def create_domain(spec_data: Any) -> Dict[str, Any]:
    spec = require_valid(spec_data)
    DOMAINS_DIR.mkdir(parents=True, exist_ok=True)
    domain_id = _unique_id(spec["name"])
    now = time.time()
    record = {"id": domain_id, "spec": spec, "created_at": now, "updated_at": now, "last_run": None}
    _write_json(_domain_file(domain_id), record)
    log_event("domain", f"Created domain '{domain_id}'", meta={"id": domain_id})
    return _public(record, with_spec=True)


def update_domain(domain_id: str, spec_data: Any) -> Optional[Dict[str, Any]]:
    record = _get_record(domain_id)
    if not record:
        return None
    record["spec"] = require_valid(spec_data)
    record["updated_at"] = time.time()
    _write_json(_domain_file(domain_id), record)
    return _public(record, with_spec=True)


def delete_domain(domain_id: str) -> bool:
    if not _get_record(domain_id):
        return False
    shutil.rmtree(_folder(domain_id), ignore_errors=True)
    log_event("domain", f"Deleted domain '{domain_id}'", meta={"id": domain_id})
    return True


# ---- runs -----------------------------------------------------------------

def make_planner_factory(planner: str):
    """`reference` replays each task's reference plan; anything else is a hub model id."""
    if planner == REFERENCE_PLANNER:
        return lambda task: ReferencePlanner(task["reference_plan"])
    shared: BaseAgentLLM = HubRuntimePlanner(model_id=planner)
    return lambda task: shared


def _run_summary(run: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": run["id"],
        "planner": run["planner"],
        "spec_hash": run["spec_hash"],
        "created_at": run["created_at"],
        "summary": run["summary"],
        "cancelled": run.get("cancelled", False),
        "exported_dataset": run.get("exported_dataset"),
    }


def run_and_save(
    domain_id: str,
    planner: str,
    *,
    task_ids: Optional[List[str]] = None,
    progress=None,
    cancelled=None,
) -> Dict[str, Any]:
    record = _get_record(domain_id)
    if not record:
        raise KeyError(domain_id)
    spec = record["spec"]
    if planner == REFERENCE_PLANNER:
        spec = {**spec, "tasks": [t for t in spec["tasks"] if t["reference_plan"]]}
        if not spec["tasks"]:
            raise ValueError("No task has a reference plan to replay.")
    evaluated = run_eval(spec, make_planner_factory(planner), task_ids=task_ids, progress=progress, cancelled=cancelled)
    run = {
        "id": uuid.uuid4().hex[:10],
        "domain_id": domain_id,
        "planner": planner,
        "spec_hash": spec_hash(record["spec"]),
        "created_at": time.time(),
        "cancelled": bool(cancelled and cancelled()),
        "summary": evaluated["summary"],
        "results": evaluated["results"],
    }
    _write_json(_runs_dir(domain_id) / f"{run['id']}.json", run)
    _prune_runs(domain_id)
    record["last_run"] = _run_summary(run)
    _write_json(_domain_file(domain_id), record)
    log_event(
        "domain",
        f"Ran '{domain_id}' with {planner}: {run['summary']['passed']}/{run['summary']['tasks']} passed",
        meta={"id": domain_id, "run": run["id"]},
    )
    return run


def _prune_runs(domain_id: str) -> None:
    files = sorted(_runs_dir(domain_id).glob("*.json"), key=lambda p: p.stat().st_mtime)
    for old in files[:-MAX_RUNS_KEPT]:
        old.unlink(missing_ok=True)


def list_runs(domain_id: str) -> List[Dict[str, Any]]:
    rows = []
    for path in _runs_dir(domain_id).glob("*.json") if _runs_dir(domain_id).exists() else []:
        run = _read_json(path)
        if run and "summary" in run:
            rows.append(_run_summary(run))
    return sorted(rows, key=lambda r: r["created_at"], reverse=True)


def get_run(domain_id: str, run_id: str) -> Optional[Dict[str, Any]]:
    if not re.match(r"^[a-f0-9]+$", run_id or ""):
        return None
    return _read_json(_runs_dir(domain_id) / f"{run_id}.json")


def export_run_to_dataset(domain_id: str, run_id: str, *, only_passed: bool = True, name: str = "") -> Dict[str, Any]:
    """Save a run's traces as an `agent` dataset that can be attached to training."""
    record = _get_record(domain_id)
    run = get_run(domain_id, run_id)
    if not record or not run:
        raise KeyError(run_id)
    texts = build_training_texts(record["spec"], run["results"], only_passed=only_passed)
    if not texts:
        raise ValueError("This run has no passing traces to export.")
    dataset = include_samples(
        name=name.strip() or f"{record['spec']['name']} traces {run_id[:6]}",
        samples=texts,
        sector="agent",
        notes=f"Agent traces from domain '{domain_id}', run {run_id}, planner {run['planner']}.",
        tags=["agent-traces", f"domain:{domain_id}"],
        source="domain-traces",
        origin="domain",
        format_name="jsonl",
        schema="agent-trace",
    )
    run["exported_dataset"] = dataset["id"]
    _write_json(_runs_dir(domain_id) / f"{run_id}.json", run)
    if (record.get("last_run") or {}).get("id") == run_id:
        record["last_run"] = _run_summary(run)
        _write_json(_domain_file(domain_id), record)
    return dataset


# ---- background job -------------------------------------------------------

_JOB_LOCK = threading.Lock()
JOB: Dict[str, Any] = {"status": "idle"}
_CANCEL = threading.Event()


def job_status() -> Dict[str, Any]:
    with _JOB_LOCK:
        return dict(JOB)


def start_job(domain_id: str, planner: str, task_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    if not _get_record(domain_id):
        raise KeyError(domain_id)
    with _JOB_LOCK:
        if JOB.get("status") == "running":
            raise RuntimeError("A domain run is already in progress.")
        _CANCEL.clear()
        JOB.clear()
        JOB.update(
            {
                "status": "running",
                "domain_id": domain_id,
                "planner": planner,
                "done": 0,
                "total": 0,
                "passed": 0,
                "started_at": time.time(),
                "run_id": None,
                "error": None,
            }
        )

    def progress(done: int, total: int, result: Dict[str, Any]) -> None:
        with _JOB_LOCK:
            JOB.update({"done": done, "total": total, "passed": JOB["passed"] + (1 if result["passed"] else 0)})

    def worker() -> None:
        try:
            run = run_and_save(domain_id, planner, task_ids=task_ids, progress=progress, cancelled=_CANCEL.is_set)
            with _JOB_LOCK:
                JOB.update({"status": "cancelled" if run["cancelled"] else "completed", "run_id": run["id"]})
        except Exception as exc:
            with _JOB_LOCK:
                JOB.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})

    threading.Thread(target=worker, daemon=True).start()
    return job_status()


def cancel_job() -> bool:
    with _JOB_LOCK:
        running = JOB.get("status") == "running"
    if running:
        _CANCEL.set()
    return running
