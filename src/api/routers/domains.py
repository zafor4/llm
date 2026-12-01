"""Domains: define a domain's tools and tasks, evaluate models on it, and turn traces into datasets."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.domains.spec import SpecError, validate_spec
from src.domains.templates import starter_spec
from src.hub import domains as store

router = APIRouter(prefix="/api/domains", tags=["Domains"])


class SpecRequest(BaseModel):
    spec: Dict[str, Any]


class RunRequest(BaseModel):
    planner: str = Field(default=store.REFERENCE_PLANNER, min_length=1)
    task_ids: Optional[List[str]] = None


class ExportRequest(BaseModel):
    only_passed: bool = True
    name: str = ""


def _not_found(domain_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Domain '{domain_id}' was not found.")


@router.get("")
@router.get("/")
def get_domains():
    return {"domains": store.list_domains(), "reference_planner": store.REFERENCE_PLANNER}


# Static routes must come before "/{domain_id}".
@router.get("/template")
def get_template():
    return {"spec": starter_spec()}


@router.post("/validate")
def validate(req: SpecRequest):
    spec, errors = validate_spec(req.spec)
    return {"valid": not errors, "errors": errors, "spec": spec if not errors else None}


@router.get("/job")
def get_job():
    return store.job_status()


@router.post("/job/cancel")
def cancel_job():
    return {"cancelled": store.cancel_job()}


@router.post("")
@router.post("/")
def create(req: SpecRequest):
    try:
        return store.create_domain(req.spec)
    except SpecError as exc:
        raise HTTPException(status_code=400, detail={"message": "The domain spec is not valid.", "errors": exc.errors}) from exc


@router.get("/{domain_id}")
def get_one(domain_id: str):
    domain = store.get_domain(domain_id)
    if domain is None:
        raise _not_found(domain_id)
    return domain


@router.put("/{domain_id}")
def update(domain_id: str, req: SpecRequest):
    try:
        domain = store.update_domain(domain_id, req.spec)
    except SpecError as exc:
        raise HTTPException(status_code=400, detail={"message": "The domain spec is not valid.", "errors": exc.errors}) from exc
    if domain is None:
        raise _not_found(domain_id)
    return domain


@router.delete("/{domain_id}")
def delete(domain_id: str):
    if not store.delete_domain(domain_id):
        raise _not_found(domain_id)
    return {"success": True, "id": domain_id}


@router.post("/{domain_id}/run")
def run(domain_id: str, req: RunRequest):
    domain = store.get_domain(domain_id)
    if domain is None:
        raise _not_found(domain_id)
    if not domain["task_count"]:
        raise HTTPException(status_code=400, detail="Add at least one eval task before running.")
    if req.planner == store.REFERENCE_PLANNER and not domain["tasks_with_plan"]:
        raise HTTPException(status_code=400, detail="No task has a reference plan to replay.")
    try:
        job = store.start_job(domain_id, req.planner, req.task_ids)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"success": True, "job": job}


@router.get("/{domain_id}/runs")
def get_runs(domain_id: str):
    if store.get_domain(domain_id) is None:
        raise _not_found(domain_id)
    return {"runs": store.list_runs(domain_id)}


@router.get("/{domain_id}/runs/{run_id}")
def get_run(domain_id: str, run_id: str):
    run = store.get_run(domain_id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' was not found.")
    return run


@router.post("/{domain_id}/runs/{run_id}/export")
def export_run(domain_id: str, run_id: str, req: ExportRequest):
    try:
        dataset = store.export_run_to_dataset(domain_id, run_id, only_passed=req.only_passed, name=req.name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' was not found.") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"success": True, "dataset": dataset}
