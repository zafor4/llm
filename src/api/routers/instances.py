"""Bases and instances: lock a trained model, replicate it per domain, specialize, version, roll back."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.routers.trainer import TrainStartRequest, start_training
from src.hub import instances as store

router = APIRouter(prefix="/api/instances", tags=["Instances"])


class CreateInstanceRequest(BaseModel):
    base_id: str
    name: str
    domain_id: str = ""
    domain_label: str = ""
    notes: str = ""


class UpdateInstanceRequest(BaseModel):
    domain_id: Optional[str] = None
    domain_label: Optional[str] = None
    notes: Optional[str] = None


class SpecializeRequest(BaseModel):
    dataset_ids: List[str] = Field(..., min_length=1)
    replay_dataset_id: Optional[str] = None
    replay_ratio: float = 0.0
    max_steps: int = 100
    learning_rate: float = 0.0002
    batch_size: int = 16
    device: str = "auto"
    cpu_threads: Optional[int] = None
    gpu_memory_fraction: Optional[float] = None
    mixed_precision: Optional[bool] = None


class RollbackRequest(BaseModel):
    version: int


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except store.InstanceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("")
@router.get("/")
def get_instances(base_id: Optional[str] = None):
    return {"instances": store.list_instances(base_id)}


# Static routes before "/{instance_id}".
@router.get("/bases")
def get_bases():
    return {"bases": store.list_bases()}


@router.post("/bases/{base_id}/lock")
def lock(base_id: str):
    return {"success": True, "base": _guard(store.lock_base, base_id)}


@router.post("/bases/{base_id}/unlock")
def unlock(base_id: str):
    return {"success": True, "base": _guard(store.unlock_base, base_id)}


@router.get("/bases/{base_id}/verify")
def verify(base_id: str):
    return _guard(store.verify_base, base_id)


@router.post("")
@router.post("/")
def create(req: CreateInstanceRequest):
    return _guard(
        store.create_instance,
        req.base_id,
        req.name,
        domain_id=req.domain_id,
        domain_label=req.domain_label,
        notes=req.notes,
    )


@router.get("/{instance_id}")
def get_one(instance_id: str):
    inst = store.get_instance(instance_id)
    if inst is None:
        raise HTTPException(status_code=404, detail=f"Instance '{instance_id}' was not found.")
    return inst


@router.patch("/{instance_id}")
def update(instance_id: str, req: UpdateInstanceRequest):
    return _guard(
        store.update_instance,
        instance_id,
        domain_id=req.domain_id,
        domain_label=req.domain_label,
        notes=req.notes,
    )


@router.delete("/{instance_id}")
def delete(instance_id: str):
    _guard(store.delete_instance, instance_id)
    return {"success": True, "id": instance_id}


@router.post("/{instance_id}/train")
def specialize(instance_id: str, req: SpecializeRequest):
    if store.get_instance(instance_id) is None:
        raise HTTPException(status_code=404, detail=f"Instance '{instance_id}' was not found.")
    return start_training(
        TrainStartRequest(
            model_name=instance_id,
            mode="continue",
            base_model=instance_id,
            instance_id=instance_id,
            dataset_ids=req.dataset_ids,
            replay_dataset_id=req.replay_dataset_id,
            replay_ratio=req.replay_ratio,
            max_steps=req.max_steps,
            learning_rate=req.learning_rate,
            batch_size=req.batch_size,
            device=req.device,
            cpu_threads=req.cpu_threads,
            gpu_memory_fraction=req.gpu_memory_fraction,
            mixed_precision=req.mixed_precision,
        )
    )


@router.post("/{instance_id}/rollback")
def rollback(instance_id: str, req: RollbackRequest):
    from src.api.routers.trainer import TRAIN_STATE

    if TRAIN_STATE.get("is_training") and TRAIN_STATE.get("instance_id") == instance_id:
        raise HTTPException(status_code=400, detail="This instance is being trained right now.")
    return _guard(store.rollback, instance_id, req.version)
