"""Sample workspace: fill the hub with small real artifacts, or remove them again."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.hub import sample

router = APIRouter(prefix="/api/sample", tags=["Sample"])


@router.get("")
@router.get("/")
def get_status():
    return sample.status()


@router.post("/load")
def load():
    try:
        return sample.start()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("")
@router.delete("/")
def remove():
    try:
        return sample.remove()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
