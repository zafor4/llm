"""Bases and instances.

A *base* is a trained model, kept stable. An *instance* is a replica of a base that is
specialized for one domain. The base is never changed: creating an instance locks it and
records a fingerprint of its weights. An instance keeps numbered versions, so a
specialization run can be undone.

Instances of SmallGPT bases are full copies of the weights. Hugging Face and Ollama
models can be bases in the catalog, but replicating them needs an adapter backend that
is not built yet.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.hub.activity import log_event
from src.hub.paths import CHECKPOINTS_DIR
from src.hub.registry import get_model, list_models, patch_record, remove_model, sync_registry

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
WEIGHT_FILES = ("best_model.pt", "final_model.pt", "training_history.json")


class InstanceError(ValueError):
    """A request about bases or instances that cannot be done; the message says why."""


def _folder(model_id: str) -> Path:
    return CHECKPOINTS_DIR / model_id


def _served_weight(folder: Path) -> Optional[Path]:
    for name in ("best_model.pt", "final_model.pt"):
        if (folder / name).exists():
            return folder / name
    return None


def weights_sha1(model_id: str) -> Optional[str]:
    """Fingerprint of the weight file the hub serves for this model."""
    weight = _served_weight(_folder(model_id))
    if weight is None:
        return None
    digest = hashlib.sha1()
    with weight.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evict_from_memory(model_id: str) -> None:
    """Drop a model from the runtime so the next load reads the weights on disk."""
    try:
        from src.hub.runtime import loaded_models, unload

        if model_id in {m["id"] for m in loaded_models()}:
            unload(model_id)
    except Exception:
        pass


# ---- bases ----------------------------------------------------------------

def replicable(record: Dict[str, Any]) -> Tuple[bool, str]:
    if record.get("provider") != "local" or record.get("kind") != "smallgpt":
        return False, "Only models trained here can be replicated for now. Hugging Face and Ollama models need an adapter backend that is not built yet."
    if not _served_weight(_folder(record["id"])):
        return False, "This model has no weight files."
    return True, ""


def _require_local(model_id: str) -> Dict[str, Any]:
    record = get_model(model_id)
    if record is None:
        raise InstanceError(f"Model '{model_id}' was not found.")
    if record.get("provider") != "local":
        raise InstanceError("Only models trained here can be locked.")
    return record


def is_locked(model_id: str) -> bool:
    record = get_model(model_id)
    return bool(record and record.get("locked"))


def lock_base(model_id: str, reason: str = "locked by you") -> Dict[str, Any]:
    record = _require_local(model_id)
    if record.get("locked"):
        return record
    sha = weights_sha1(model_id)
    if sha is None:
        raise InstanceError("This model has no weight files to lock.")
    log_event("instances", f"Locked base '{model_id}'", meta={"id": model_id})
    return patch_record(model_id, {"locked": True, "lock": {"sha1": sha, "at": time.time(), "reason": reason}})


def instance_count(model_id: str) -> int:
    return sum(1 for m in list_models() if (m.get("instance") or {}).get("base_id") == model_id)


def unlock_base(model_id: str) -> Dict[str, Any]:
    record = _require_local(model_id)
    count = instance_count(model_id)
    if count:
        raise InstanceError(f"{count} instance(s) were made from this base, so it stays locked.")
    return patch_record(model_id, {"locked": False, "lock": None})


def verify_base(model_id: str) -> Dict[str, Any]:
    record = _require_local(model_id)
    lock = record.get("lock") or {}
    current = weights_sha1(model_id)
    return {
        "id": model_id,
        "locked": bool(record.get("locked")),
        "intact": bool(lock) and current == lock.get("sha1"),
        "expected": lock.get("sha1"),
        "actual": current,
    }


def list_bases() -> List[Dict[str, Any]]:
    """Every model that can serve as a base, with lock state and how many instances it has."""
    rows = []
    for rec in list_models():
        if rec.get("role") == "instance":
            continue
        ok, reason = replicable(rec)
        rows.append(
            {
                "id": rec["id"],
                "name": rec.get("name", rec["id"]),
                "provider": rec.get("provider"),
                "kind": rec.get("kind"),
                "locked": bool(rec.get("locked")),
                "lock": rec.get("lock"),
                "instance_count": instance_count(rec["id"]),
                "can_replicate": ok,
                "reason": reason,
                "val_perplexity": (rec.get("metrics") or {}).get("val_perplexity"),
            }
        )
    return rows


# ---- instances ------------------------------------------------------------

def _copy_weights(src: Path, dst: Path, *, with_history: bool = True) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in WEIGHT_FILES:
        if name == "training_history.json" and not with_history:
            continue
        source = src / name
        target = dst / name
        if source.exists():
            shutil.copy2(source, target)
        elif target.exists():
            target.unlink()


def _public(record: Dict[str, Any]) -> Dict[str, Any]:
    meta = dict(record.get("instance") or {})
    return {
        "id": record["id"],
        "name": record.get("name", record["id"]),
        "locked": bool(record.get("locked")),
        "notes": record.get("notes", ""),
        "val_perplexity": (record.get("metrics") or {}).get("val_perplexity"),
        **meta,
    }


def create_instance(
    base_id: str,
    name: str,
    *,
    domain_id: str = "",
    domain_label: str = "",
    notes: str = "",
) -> Dict[str, Any]:
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise InstanceError("Name may use letters, digits, '.', '_' and '-' (up to 64 characters).")
    base = get_model(base_id)
    if base is None:
        raise InstanceError(f"Base '{base_id}' was not found.")
    ok, reason = replicable(base)
    if not ok:
        raise InstanceError(reason)
    if get_model(name) is not None or _folder(name).exists():
        raise InstanceError(f"A model named '{name}' already exists.")

    domain_name = ""
    if domain_id:
        from src.hub.domains import get_domain

        domain = get_domain(domain_id)
        if domain is None:
            raise InstanceError(f"Domain '{domain_id}' was not found.")
        domain_name = domain["name"]
    if not (domain_id or domain_label.strip()):
        raise InstanceError("Say what this instance is for: pick a domain or write a label such as 'E-commerce'.")

    lock_base(base_id, reason=f"replicated as '{name}'")
    _copy_weights(_folder(base_id), _folder(name), with_history=False)
    sync_registry()
    now = time.time()
    meta = {
        "base_id": base_id,
        "base_name": base.get("name", base_id),
        "base_sha1": (get_model(base_id) or {}).get("lock", {}).get("sha1"),
        "domain_id": domain_id,
        "domain_name": domain_name,
        "domain_label": domain_label.strip() or domain_name,
        "version": 1,
        "versions": [
            {
                "version": 1,
                "parent": None,
                "created_at": now,
                "note": f"Replica of {base_id}",
                "snapshot": False,
                "datasets": [],
                "metrics": {},
            }
        ],
        "created_at": now,
    }
    record = patch_record(name, {"role": "instance", "instance": meta, "notes": notes})
    log_event("instances", f"Created instance '{name}' from '{base_id}'", meta={"id": name, "base": base_id})
    return _public(record)


def list_instances(base_id: Optional[str] = None) -> List[Dict[str, Any]]:
    rows = []
    for rec in list_models():
        meta = rec.get("instance")
        if rec.get("role") != "instance" or not meta:
            continue
        if base_id and meta.get("base_id") != base_id:
            continue
        rows.append(_public(rec))
    return sorted(rows, key=lambda r: r.get("created_at", 0), reverse=True)


def get_instance(instance_id: str) -> Optional[Dict[str, Any]]:
    rec = get_model(instance_id)
    if rec is None or rec.get("role") != "instance" or not rec.get("instance"):
        return None
    return _public(rec)


def _require_instance(instance_id: str) -> Dict[str, Any]:
    inst = get_instance(instance_id)
    if inst is None:
        raise InstanceError(f"Instance '{instance_id}' was not found.")
    return inst


def _save_meta(instance_id: str, meta: Dict[str, Any], **extra: Any) -> None:
    patch_record(instance_id, {"instance": meta, **extra})


def _meta(inst: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("base_id", "base_name", "base_sha1", "domain_id", "domain_name", "domain_label", "version", "versions", "created_at")
    return {k: inst[k] for k in keys if k in inst}


def update_instance(instance_id: str, *, domain_id: Optional[str] = None, domain_label: Optional[str] = None, notes: Optional[str] = None) -> Dict[str, Any]:
    inst = _require_instance(instance_id)
    meta = _meta(inst)
    if domain_id is not None:
        if domain_id:
            from src.hub.domains import get_domain

            domain = get_domain(domain_id)
            if domain is None:
                raise InstanceError(f"Domain '{domain_id}' was not found.")
            meta["domain_id"], meta["domain_name"] = domain_id, domain["name"]
            meta["domain_label"] = domain_label or domain["name"]
        else:
            meta["domain_id"], meta["domain_name"] = "", ""
    if domain_label is not None and domain_label.strip():
        meta["domain_label"] = domain_label.strip()
    extra = {"notes": notes} if notes is not None else {}
    _save_meta(instance_id, meta, **extra)
    return _require_instance(instance_id)


def delete_instance(instance_id: str) -> bool:
    _require_instance(instance_id)
    evict_from_memory(instance_id)
    remove_model(instance_id, delete_files=True)
    log_event("instances", f"Deleted instance '{instance_id}'", meta={"id": instance_id})
    return True


# ---- versions -------------------------------------------------------------

def _snapshot_dir(instance_id: str, version: int) -> Path:
    return _folder(instance_id) / "versions" / f"v{version}"


def begin_version(instance_id: str) -> int:
    """Snapshot the live weights before a training run changes them. Returns the live version."""
    inst = _require_instance(instance_id)
    if inst.get("locked"):
        raise InstanceError(f"Instance '{instance_id}' is locked.")
    live = inst["version"]
    _copy_weights(_folder(instance_id), _snapshot_dir(instance_id, live))
    return live


def abort_version(instance_id: str, live_version: int) -> None:
    """A run was cancelled or failed: put the snapshot back so the instance is unchanged."""
    snap = _snapshot_dir(instance_id, live_version)
    if snap.exists():
        _copy_weights(snap, _folder(instance_id))
    evict_from_memory(instance_id)
    sync_registry()


def commit_version(instance_id: str, live_version: int, entry: Dict[str, Any]) -> Dict[str, Any]:
    """A run finished: record it as the new live version."""
    inst = _require_instance(instance_id)
    meta = _meta(inst)
    next_version = max(v["version"] for v in meta["versions"]) + 1
    for v in meta["versions"]:
        if v["version"] == live_version:
            v["snapshot"] = True
    meta["versions"].append(
        {
            "version": next_version,
            "parent": live_version,
            "created_at": time.time(),
            "snapshot": False,
            **entry,
        }
    )
    meta["version"] = next_version
    evict_from_memory(instance_id)
    sync_registry()
    _save_meta(instance_id, meta)
    return _require_instance(instance_id)


def rollback(instance_id: str, version: int) -> Dict[str, Any]:
    inst = _require_instance(instance_id)
    meta = _meta(inst)
    live = meta["version"]
    if version == live:
        raise InstanceError(f"Version {version} is already live.")
    snap = _snapshot_dir(instance_id, version)
    if not any(v["version"] == version for v in meta["versions"]) or not snap.exists():
        raise InstanceError(f"Version {version} has no saved weights.")
    _copy_weights(_folder(instance_id), _snapshot_dir(instance_id, live))
    for v in meta["versions"]:
        if v["version"] == live:
            v["snapshot"] = True
    _copy_weights(snap, _folder(instance_id))
    meta["version"] = version
    evict_from_memory(instance_id)
    sync_registry()
    _save_meta(instance_id, meta)
    log_event("instances", f"Rolled '{instance_id}' back to v{version}", meta={"id": instance_id})
    return _require_instance(instance_id)
