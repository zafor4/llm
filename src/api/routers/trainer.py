"""Training jobs: base training (scratch or continue) and instance specialization.

One job runs at a time. Every job can mix several datasets, blend in replay data, and run
on the resources the caller allocates (device, CPU threads, GPU memory share, precision).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader

from src.data.dataset import CausalLMDataset, build_and_split_corpus
from src.data.tokenizer import BPETokenizerWrapper
from src.hub import instances as instances_mod
from src.hub.activity import log_event
from src.hub.datasets import (
    BUILTIN_CODE_ID,
    ensure_builtin_datasets,
    get_dataset,
    load_dataset_texts,
    mark_dataset_used,
)
from src.hub.mixer import mix_corpus
from src.hub.paths import CHECKPOINTS_DIR, DEFAULT_TOKENIZER, JOBS_PATH, ensure_hub_dirs
from src.hub.registry import get_model, sync_registry
from src.hub.resources import applied_allocation, resolve_allocation
from src.model.config import GPTConfig
from src.model.transformer import SmallGPT
from src.training.evaluate import perplexity_on_texts
from src.training.trainer import GPTTrainer, TrainingArgs

router = APIRouter(prefix="/api/trainer", tags=["Trainer"])

MAX_REFERENCE_TEXTS = 200


def _idle_state() -> Dict[str, Any]:
    return {
        "is_training": False,
        "cancel_requested": False,
        "job_id": "",
        "model_name": "",
        "mode": "scratch",
        "base_model": "",
        "instance_id": "",
        "dataset_id": "",
        "dataset_ids": [],
        "dataset_name": "",
        "replay": None,
        "allocation": None,
        "metrics": None,
        "current_step": 0,
        "total_steps": 0,
        "current_loss": 0.0,
        "val_loss": 0.0,
        "val_perplexity": 0.0,
        "tokens_per_sec": 0.0,
        "peak_vram_mb": 0.0,
        "status": "IDLE",
        "error_message": "",
        "history": [],
    }


TRAIN_STATE: Dict[str, Any] = _idle_state()

_TRAINER: Optional[GPTTrainer] = None
_LOCK = threading.Lock()


class TrainStartRequest(BaseModel):
    model_name: str = "Custom-GPT-Micro"
    mode: str = Field("scratch", description="scratch | continue")
    base_model: Optional[str] = None
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    block_size: int = 128
    learning_rate: float = 0.0005
    batch_size: int = 16
    max_steps: int = 100
    dataset_id: Optional[str] = None
    dataset_ids: Optional[List[str]] = Field(None, description="Several datasets blended into one corpus")
    corpus_text: Optional[str] = ""
    replay_dataset_id: Optional[str] = Field(None, description="Dataset used to keep earlier abilities")
    replay_ratio: float = Field(0.0, description="Share of the training corpus taken from the replay dataset")
    instance_id: Optional[str] = Field(None, description="Specialize this instance in place (adds a version)")
    device: str = "auto"
    cpu_threads: Optional[int] = None
    gpu_memory_fraction: Optional[float] = None
    mixed_precision: Optional[bool] = None


def job_history() -> List[Dict[str, Any]]:
    if not JOBS_PATH.exists():
        return []
    try:
        data = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
        return list(reversed(data)) if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _append_job(record: Dict[str, Any]) -> None:
    ensure_hub_dirs()
    rows = []
    if JOBS_PATH.exists():
        try:
            rows = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            rows = []
    rows.append(record)
    JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOBS_PATH.write_text(json.dumps(rows[-80:], indent=2), encoding="utf-8")


def _apply_log(log: Dict[str, Any]) -> None:
    TRAIN_STATE["current_step"] = log.get("step", TRAIN_STATE["current_step"])
    TRAIN_STATE["current_loss"] = round(float(log.get("train_loss") or 0.0), 4)
    TRAIN_STATE["val_loss"] = round(float(log.get("val_loss") or 0.0), 4)
    TRAIN_STATE["val_perplexity"] = round(float(log.get("val_perplexity") or 0.0), 2)
    TRAIN_STATE["tokens_per_sec"] = round(float(log.get("tokens_per_sec") or 0.0), 1)
    if "peak_gpu_mb" in log:
        TRAIN_STATE["peak_vram_mb"] = round(float(log["peak_gpu_mb"]), 1)
    if not log.get("partial"):
        TRAIN_STATE["history"].append({k: v for k, v in log.items() if k != "partial"})


def _load_base_checkpoint(name: str, device: str) -> Tuple[SmallGPT, GPTConfig]:
    folder = CHECKPOINTS_DIR / name
    ckpt = folder / "best_model.pt"
    if not ckpt.exists():
        ckpt = folder / "final_model.pt"
    if not ckpt.exists():
        raise RuntimeError(f"Base checkpoint '{name}' not found.")
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    config = GPTConfig.from_dict(payload["config"])
    model = SmallGPT(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model, config


def _dataset_ids(req: TrainStartRequest) -> List[str]:
    ids = [i.strip() for i in (req.dataset_ids or []) if i and i.strip()]
    if not ids and req.dataset_id and req.dataset_id.strip():
        ids = [req.dataset_id.strip()]
    seen: List[str] = []
    for i in ids:
        if i not in seen:
            seen.append(i)
    return seen


def _resolve_corpus(req: TrainStartRequest) -> Tuple[List[str], List[str], str]:
    """Return (texts, dataset ids used, display name)."""
    ids = _dataset_ids(req)
    if ids:
        corpus: List[str] = []
        names: List[str] = []
        for dataset_id in ids:
            ds = get_dataset(dataset_id)
            if ds is None:
                raise RuntimeError(f"Dataset '{dataset_id}' is not in the library.")
            corpus.extend(load_dataset_texts(dataset_id))
            names.append(ds.get("name") or dataset_id)
        return corpus, ids, " + ".join(names)
    if req.corpus_text and len(req.corpus_text.strip()) > 10:
        corpus = [s.strip() for s in req.corpus_text.split("\n\n") if len(s.strip()) > 2]
        return corpus, [], "pasted-one-off"
    ds = get_dataset(BUILTIN_CODE_ID)
    return load_dataset_texts(BUILTIN_CODE_ID), [BUILTIN_CODE_ID], (ds or {}).get("name") or BUILTIN_CODE_ID


def _lineage_ids(model_id: str) -> List[str]:
    chain: List[str] = []
    current: Optional[str] = model_id
    while current and current not in chain:
        chain.append(current)
        rec = get_model(current) or {}
        current = (rec.get("instance") or {}).get("base_id")
    return chain


def _base_dataset_id(model_id: str) -> Optional[str]:
    """The dataset the model (or its ancestors) was last trained on, used as the default reference."""
    chain = _lineage_ids(model_id)
    for job in job_history():
        if job.get("model_name") in chain and job.get("status") == "COMPLETED" and job.get("dataset_id"):
            return job["dataset_id"]
    return None


def _reference_split(req: TrainStartRequest, model_id: str) -> Tuple[Optional[str], List[str], List[str]]:
    """Reference dataset for the retention check: (id, held-out texts, replay pool)."""
    if req.replay_dataset_id:
        ref_id = req.replay_dataset_id
    else:
        ref_id = _base_dataset_id(model_id) or BUILTIN_CODE_ID
    if get_dataset(ref_id) is None:
        return None, [], []
    texts = load_dataset_texts(ref_id)
    train_part, val_part, _ = build_and_split_corpus(texts)
    held_out = (val_part or texts[:20])[:MAX_REFERENCE_TEXTS]
    pool = train_part if train_part else texts
    return ref_id, held_out, pool


def _job_record(req: TrainStartRequest, job_id: str, **extra: Any) -> Dict[str, Any]:
    return {
        "job_id": job_id,
        "model_name": req.model_name,
        "mode": req.mode,
        "base_model": req.base_model,
        "instance_id": req.instance_id or "",
        "finished_at": time.time(),
        **extra,
    }


def _training_worker(req: TrainStartRequest, job_id: str, allocation: Dict[str, Any]):
    global _TRAINER
    TRAIN_STATE.clear()
    TRAIN_STATE.update(_idle_state())
    TRAIN_STATE.update(
        {
            "is_training": True,
            "job_id": job_id,
            "status": "TRAINING",
            "model_name": req.model_name,
            "mode": req.mode,
            "base_model": req.base_model or "",
            "instance_id": req.instance_id or "",
            "allocation": allocation,
            "total_steps": req.max_steps,
        }
    )
    kind = "specialization" if req.instance_id else req.mode
    log_event("training", f"Started {kind} job for '{req.model_name}'", meta={"job_id": job_id})

    live_version: Optional[int] = None
    try:
        ensure_builtin_datasets()
        corpus, used_ids, dataset_name = _resolve_corpus(req)
        if len(corpus) < 1:
            raise RuntimeError("The selected dataset has no training samples.")
        TRAIN_STATE.update({"dataset_id": used_ids[0] if used_ids else "", "dataset_ids": used_ids, "dataset_name": dataset_name})
        for dataset_id in used_ids:
            mark_dataset_used(dataset_id, req.model_name)

        primary_train, val_texts, _ = build_and_split_corpus(corpus)
        reference_id, reference_texts, replay_pool = (None, [], [])
        if req.instance_id or (req.replay_dataset_id and req.replay_ratio > 0):
            reference_id, reference_texts, replay_pool = _reference_split(req, req.instance_id or req.base_model or "")
        train_texts = primary_train
        replay_used = 0
        if req.replay_dataset_id and req.replay_ratio > 0:
            train_texts = mix_corpus(primary_train, replay_pool, req.replay_ratio)
            replay_used = len(train_texts) - len(primary_train)
        TRAIN_STATE["replay"] = (
            {"dataset_id": req.replay_dataset_id, "ratio": req.replay_ratio, "samples": replay_used}
            if replay_used
            else None
        )

        if DEFAULT_TOKENIZER.exists():
            tokenizer = BPETokenizerWrapper.load(DEFAULT_TOKENIZER)
        else:
            tokenizer = BPETokenizerWrapper(vocab_size=500).train_from_iterator(corpus)

        train_tokens = [tok for t in train_texts for tok in tokenizer.encode(t, add_special_tokens=True)]
        val_tokens = [tok for t in val_texts for tok in tokenizer.encode(t, add_special_tokens=True)]

        device = allocation["device"]
        with applied_allocation(allocation):
            if req.mode == "continue" and req.base_model:
                model, gpt_config = _load_base_checkpoint(req.base_model, device)
                block_size = gpt_config.block_size
            else:
                gpt_config = GPTConfig(
                    vocab_size=tokenizer.vocab_size,
                    block_size=req.block_size,
                    n_layer=req.n_layer,
                    n_head=req.n_head,
                    n_embd=req.n_embd,
                    dropout=0.1,
                    tie_weights=True,
                )
                model = SmallGPT(gpt_config).to(device)
                block_size = req.block_size

            def score(m, texts: List[str]) -> Optional[float]:
                return perplexity_on_texts(m, tokenizer, texts, block_size=block_size, device=device, batch_size=req.batch_size)

            metrics: Dict[str, Any] = {}
            if req.instance_id:
                metrics["domain_ppl_before"] = score(model, val_texts)
                metrics["reference_dataset"] = reference_id
                metrics["reference_ppl_before"] = score(model, reference_texts)
                live_version = instances_mod.begin_version(req.instance_id)

            train_loader = DataLoader(
                CausalLMDataset(train_tokens, block_size=block_size), batch_size=req.batch_size, shuffle=True
            )
            val_loader = DataLoader(
                CausalLMDataset(val_tokens, block_size=block_size), batch_size=req.batch_size, shuffle=False
            )

            ckpt_dir = CHECKPOINTS_DIR / req.model_name
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            args = TrainingArgs(
                learning_rate=req.learning_rate,
                min_learning_rate=req.learning_rate * 0.1,
                warmup_steps=max(5, req.max_steps // 10),
                max_steps=req.max_steps,
                eval_interval=max(10, req.max_steps // 4),
                batch_size=req.batch_size,
                device=device,
                mixed_precision=allocation["mixed_precision"],
                checkpoint_dir=str(ckpt_dir),
                seed=42,
            )
            trainer = GPTTrainer(model, args, train_loader, val_loader)
            _TRAINER = trainer
            summary = trainer.train(
                on_log=_apply_log,
                should_stop=lambda: TRAIN_STATE.get("cancel_requested", False),
            )
            cancelled = bool(TRAIN_STATE.get("cancel_requested"))

            version_info: Optional[Dict[str, Any]] = None
            if req.instance_id:
                if cancelled:
                    instances_mod.abort_version(req.instance_id, live_version)
                    live_version = None
                else:
                    trained, _ = _load_base_checkpoint(req.instance_id, device)
                    metrics["domain_ppl_after"] = score(trained, val_texts)
                    metrics["reference_ppl_after"] = score(trained, reference_texts)
                    before, after = metrics.get("reference_ppl_before"), metrics.get("reference_ppl_after")
                    metrics["retention_ratio"] = round(after / before, 3) if before and after else None
                    metrics["best_val_loss"] = summary.get("best_val_loss")
                    version_info = instances_mod.commit_version(
                        req.instance_id,
                        live_version,
                        {
                            "note": f"Specialized on {dataset_name}",
                            "datasets": used_ids,
                            "steps": summary.get("final_step"),
                            "learning_rate": req.learning_rate,
                            "replay": TRAIN_STATE["replay"],
                            "allocation": allocation,
                            "metrics": metrics,
                        },
                    )
                    live_version = None
            TRAIN_STATE["metrics"] = metrics or None

        sync_registry()
        TRAIN_STATE["status"] = "CANCELLED" if cancelled else "COMPLETED"
        _append_job(
            _job_record(
                req,
                job_id,
                dataset_id=used_ids[0] if used_ids else "",
                dataset_ids=used_ids,
                dataset_name=dataset_name,
                sample_count=len(corpus),
                replay=TRAIN_STATE["replay"],
                allocation=allocation,
                metrics=metrics or None,
                status=TRAIN_STATE["status"],
                best_val_loss=summary.get("best_val_loss"),
                steps=summary.get("final_step"),
            )
        )
        log_event("training", f"Job {TRAIN_STATE['status']} for '{req.model_name}'", meta={"job_id": job_id})
    except Exception as exc:
        if req.instance_id and live_version is not None:
            try:
                instances_mod.abort_version(req.instance_id, live_version)
            except Exception:
                pass
        TRAIN_STATE["status"] = "ERROR"
        TRAIN_STATE["error_message"] = str(exc)
        _append_job(_job_record(req, job_id, status="ERROR", error=str(exc)))
        log_event("training", f"Training error: {exc}", level="error", meta={"job_id": job_id})
    finally:
        TRAIN_STATE["is_training"] = False
        _TRAINER = None


def _check_request(req: TrainStartRequest) -> Dict[str, Any]:
    """Validate everything that can be known before the job starts. Returns the resolved allocation."""
    if req.mode not in {"scratch", "continue"}:
        raise HTTPException(status_code=400, detail="Mode must be scratch or continue.")
    if req.mode == "continue" and not req.base_model:
        raise HTTPException(status_code=400, detail="Continue mode requires base_model.")
    if not 0.0 <= req.replay_ratio < 1.0:
        raise HTTPException(status_code=400, detail="Replay share must be at least 0 and below 1.")
    if req.replay_ratio > 0 and not req.replay_dataset_id:
        raise HTTPException(status_code=400, detail="Pick a replay dataset to use a replay share.")
    if req.max_steps < 1 or req.batch_size < 1:
        raise HTTPException(status_code=400, detail="Steps and batch size must be at least 1.")

    for dataset_id in _dataset_ids(req) + ([req.replay_dataset_id] if req.replay_dataset_id else []):
        if get_dataset(dataset_id) is None:
            raise HTTPException(status_code=400, detail=f"Dataset '{dataset_id}' is not in the library.")

    if req.instance_id:
        inst = instances_mod.get_instance(req.instance_id)
        if inst is None:
            raise HTTPException(status_code=400, detail=f"Instance '{req.instance_id}' was not found.")
        if inst.get("locked"):
            raise HTTPException(status_code=400, detail=f"Instance '{req.instance_id}' is locked.")
        if not _dataset_ids(req) and not (req.corpus_text or "").strip():
            raise HTTPException(status_code=400, detail="Choose at least one dataset for the domain.")
    else:
        existing = get_model(req.model_name)
        if existing is not None:
            if existing.get("locked"):
                raise HTTPException(status_code=400, detail=f"'{req.model_name}' is a locked base and cannot be changed. Pick a new name.")
            if existing.get("role") == "instance":
                raise HTTPException(status_code=400, detail=f"'{req.model_name}' is an instance. Specialize it from the Instances page.")
            if req.mode == "scratch":
                raise HTTPException(status_code=400, detail=f"A model named '{req.model_name}' already exists. Pick a new name.")
        if req.mode == "continue":
            base = get_model(req.base_model or "")
            if base is None or base.get("provider") != "local":
                raise HTTPException(status_code=400, detail=f"'{req.base_model}' is not a model trained here.")

    try:
        return resolve_allocation(req.device, req.cpu_threads, req.gpu_memory_fraction, req.mixed_precision)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/start")
def start_training(req: TrainStartRequest):
    with _LOCK:
        if TRAIN_STATE["is_training"]:
            raise HTTPException(status_code=400, detail="Training is already in progress.")
        if req.instance_id:
            req = req.model_copy(update={"model_name": req.instance_id, "mode": "continue", "base_model": req.instance_id})
        allocation = _check_request(req)
        job_id = f"job-{int(time.time() * 1000)}"
        TRAIN_STATE["is_training"] = True  # reserve the slot before the thread starts
        thread = threading.Thread(target=_training_worker, args=(req, job_id, allocation), daemon=True)
        thread.start()
    return {"success": True, "status": "success", "job_id": job_id, "message": f"Training started for '{req.model_name}'", "allocation": allocation}


@router.post("/cancel")
def cancel_training():
    if not TRAIN_STATE["is_training"]:
        raise HTTPException(status_code=400, detail="No training job is running.")
    TRAIN_STATE["cancel_requested"] = True
    if _TRAINER is not None:
        _TRAINER.request_stop()
    log_event("training", "Cancel requested", meta={"job_id": TRAIN_STATE.get("job_id")})
    return {"success": True, "status": "success"}


@router.get("/status")
def get_training_status():
    return TRAIN_STATE


@router.get("/jobs")
def get_training_jobs():
    return {"jobs": job_history()}
