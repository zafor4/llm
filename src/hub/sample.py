"""Sample workspace: real, small artifacts so every page has something to show.

Nothing here is faked. It includes datasets, saves the starter domain and runs it, trains a
tiny base model, replicates it into an instance, and specializes that instance twice, so
versions and before/after measurements come from actual training runs. Every id it creates
is written to a manifest, so removing the sample never touches your own work.
"""

from __future__ import annotations

import json
import random
import threading
import time
from typing import Any, Dict, List, Optional

from src.domains.templates import starter_spec
from src.hub import datasets as datasets_mod
from src.hub import domains as domains_mod
from src.hub import instances as instances_mod
from src.hub.activity import log_event
from src.hub.paths import RESULTS_DIR
from src.hub.registry import get_model, remove_model

MANIFEST_PATH = RESULTS_DIR / "sample_manifest.json"

IDS = {
    "general": "sample-general",
    "chat": "sample-chat",
    "shop": "sample-shop",
    "traces": "sample-agent-traces",
    "base": "sample-base",
    "instance": "sample-shop-assistant",
}
STAGES = [
    "Including datasets",
    "Saving the starter domain",
    "Running its tasks and saving traces",
    "Training a small base model",
    "Replicating it as a domain instance",
    "Specializing the instance (run 1)",
    "Specializing the instance (run 2)",
]


# ---- content --------------------------------------------------------------

def general_samples() -> List[str]:
    rng = random.Random(7)
    subjects = ["The river", "A small robot", "Our teacher", "The old library", "A curious cat", "The market", "Every morning the baker"]
    verbs = ["carries", "finds", "builds", "remembers", "paints", "repairs", "shares"]
    objects = ["a quiet story", "two bright lanterns", "the broken clock", "a map of the town", "warm bread", "an old song", "a long letter"]
    tails = ["before sunrise.", "while the rain falls.", "for everyone nearby.", "with great care.", "and then rests.", "near the bridge."]
    out = []
    for _ in range(90):
        out.append(f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} {rng.choice(tails)}")
    return list(dict.fromkeys(out))


def chat_samples() -> List[str]:
    pairs = [
        ("Hello", "Hello! How can I help you today?"),
        ("Thanks for your help", "You are welcome. Is there anything else you need?"),
        ("Can you explain what a base model is?", "A base model is a trained model kept stable so copies can be specialized from it."),
        ("What is an instance?", "An instance is a copy of a base model that is trained for one specific domain."),
        ("How do I add data?", "Open Datasets and include a file, a folder, or pasted text."),
        ("Why use replay data?", "Replay data helps a specialized model keep the skills it had before."),
        ("Goodbye", "Goodbye. Come back any time."),
        ("What can you do?", "I can answer questions and use tools when a domain gives me some."),
        ("Is my data private?", "Yes. Everything stays on this computer."),
        ("How long does training take?", "Small models train in minutes. Larger ones take longer."),
    ]
    out = []
    for i in range(4):
        for q, a in pairs:
            suffix = "" if i == 0 else f" (variation {i})"
            out.append(f"User: {q}{suffix}\nAssistant:\n{a}")
    return out


def shop_samples() -> List[str]:
    rng = random.Random(11)
    customers = ["Asha", "Ben", "Cara", "Dev", "Esra", "Farid", "Gita", "Hugo"]
    items = [("Desk lamp", 39.0), ("Notebook set", 18.5), ("Headphones", 79.0), ("Water bottle", 14.0), ("Backpack", 52.0), ("Keyboard", 64.0)]
    states = ["processing", "shipped", "delivered", "cancelled"]
    out = []
    for i in range(80):
        who = rng.choice(customers)
        item, price = rng.choice(items)
        state = rng.choice(states)
        out.append(f"Order {1000 + i} for {who}: {item}, status {state}, total {price:.2f}.")
    out += [
        "Policy: items can be returned within 30 days if unused.",
        "Policy: standard shipping takes 3 to 5 business days.",
        "Policy: processing orders can be cancelled; shipped orders cannot, so open a ticket.",
        "Support rule: always look up an order before answering about its status.",
        "Support rule: never guess an order status. Use the order tool.",
    ] * 6
    return out


# ---- manifest and status --------------------------------------------------

def _read_manifest() -> Dict[str, Any]:
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_manifest(data: Dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _remember(kind: str, value: str) -> None:
    data = _read_manifest()
    items = data.setdefault(kind, [])
    if value not in items:
        items.append(value)
    _write_manifest(data)


_LOCK = threading.Lock()
STATUS: Dict[str, Any] = {"status": "idle", "stage": "", "stages_done": 0, "stages_total": len(STAGES), "error": None}


def status() -> Dict[str, Any]:
    with _LOCK:
        out = dict(STATUS)
    out["present"] = bool(_read_manifest())
    return out


def _set(**kw: Any) -> None:
    with _LOCK:
        STATUS.update(kw)


# ---- steps ----------------------------------------------------------------

def _include_datasets() -> None:
    specs = [
        (IDS["general"], "Sample: everyday sentences", "general", general_samples(), ["sample"]),
        (IDS["chat"], "Sample: short conversations", "chat", chat_samples(), ["sample"]),
        (IDS["shop"], "Sample: shop orders and policies", "general", shop_samples(), ["sample", "domain:shop"]),
    ]
    for dataset_id, name, sector, samples, tags in specs:
        if datasets_mod.get_dataset(dataset_id) is None:
            datasets_mod.include_samples(
                name=name,
                samples=samples,
                sector=sector,
                dataset_id=dataset_id,
                tags=tags,
                notes="Created by the sample workspace. Safe to delete.",
                source="sample",
                origin="sample",
            )
        _remember("datasets", dataset_id)


def _domain_id() -> Optional[str]:
    return (_read_manifest().get("domains") or [None])[0]


def _ensure_domain() -> str:
    existing = _domain_id()
    if existing and domains_mod.get_domain(existing):
        return existing
    spec = starter_spec()
    spec["name"] = "Sample: support desk"
    created = domains_mod.create_domain(spec)
    _remember("domains", created["id"])
    return created["id"]


def _ensure_traces(domain_id: str) -> None:
    if datasets_mod.get_dataset(IDS["traces"]) is not None:
        _remember("datasets", IDS["traces"])
        return
    run = domains_mod.run_and_save(domain_id, domains_mod.REFERENCE_PLANNER)
    dataset = domains_mod.export_run_to_dataset(
        domain_id, run["id"], name="Sample agent traces"
    )
    # The id comes from the name; keep the manifest honest if it differs.
    _remember("datasets", dataset["id"])


def _train(**kwargs: Any) -> None:
    """Run one training job to completion on this thread, sharing the trainer's one-job slot."""
    from src.api.routers import trainer as t

    req = t.TrainStartRequest(**kwargs)
    if req.instance_id:
        req = req.model_copy(update={"model_name": req.instance_id, "mode": "continue", "base_model": req.instance_id})
    with t._LOCK:
        if t.TRAIN_STATE["is_training"]:
            raise RuntimeError("A training job is already running. Try again when it finishes.")
        allocation = t._check_request(req)
        t.TRAIN_STATE["is_training"] = True
    t._training_worker(req, f"job-sample-{int(time.time() * 1000)}", allocation)
    if t.TRAIN_STATE.get("status") != "COMPLETED":
        raise RuntimeError(t.TRAIN_STATE.get("error_message") or f"Training ended as {t.TRAIN_STATE.get('status')}.")


def _ensure_base() -> None:
    if get_model(IDS["base"]) is None:
        _train(
            model_name=IDS["base"],
            mode="scratch",
            n_layer=2,
            n_head=2,
            n_embd=64,
            block_size=64,
            batch_size=8,
            learning_rate=0.003,
            max_steps=120,
            dataset_ids=[IDS["general"], IDS["chat"]],
            device="cpu",
        )
    _remember("models", IDS["base"])


def _ensure_instance(domain_id: str) -> None:
    if instances_mod.get_instance(IDS["instance"]) is None:
        instances_mod.create_instance(
            IDS["base"], IDS["instance"], domain_id=domain_id, notes="Created by the sample workspace."
        )
    _remember("models", IDS["instance"])


def _specialize(dataset_ids: List[str], replay: str) -> None:
    inst = instances_mod.get_instance(IDS["instance"]) or {}
    wanted = sorted(dataset_ids)
    if any(sorted(v.get("datasets") or []) == wanted for v in inst.get("versions", [])):
        return
    _train(
        instance_id=IDS["instance"],
        dataset_ids=dataset_ids,
        replay_dataset_id=replay,
        replay_ratio=0.25,
        learning_rate=0.002,
        batch_size=8,
        max_steps=80,
        device="cpu",
    )


def _run() -> None:
    try:
        _set(stage=STAGES[0], stages_done=0)
        _include_datasets()
        _set(stage=STAGES[1], stages_done=1)
        domain_id = _ensure_domain()
        _set(stage=STAGES[2], stages_done=2)
        _ensure_traces(domain_id)
        _set(stage=STAGES[3], stages_done=3)
        _ensure_base()
        _set(stage=STAGES[4], stages_done=4)
        _ensure_instance(domain_id)
        _set(stage=STAGES[5], stages_done=5)
        _specialize([IDS["shop"]], IDS["general"])
        _set(stage=STAGES[6], stages_done=6)
        _specialize([IDS["shop"], IDS["traces"]], IDS["chat"])
        _set(status="completed", stage="Done", stages_done=len(STAGES))
        log_event("sample", "Sample workspace is ready")
    except Exception as exc:
        _set(status="failed", error=f"{type(exc).__name__}: {exc}")
        log_event("sample", f"Sample workspace failed: {exc}", level="error")


def start() -> Dict[str, Any]:
    with _LOCK:
        if STATUS["status"] == "running":
            raise RuntimeError("The sample workspace is already being prepared.")
        STATUS.update({"status": "running", "stage": STAGES[0], "stages_done": 0, "error": None})
    threading.Thread(target=_run, daemon=True).start()
    return status()


def remove() -> Dict[str, Any]:
    """Delete only what the sample created, newest dependencies first."""
    with _LOCK:
        if STATUS["status"] == "running":
            raise RuntimeError("Wait for the sample workspace to finish before removing it.")
    from src.api.routers import trainer as t

    if t.TRAIN_STATE.get("is_training"):
        raise RuntimeError("A training job is running. Remove the sample after it finishes.")

    manifest = _read_manifest()
    removed: List[str] = []
    models = manifest.get("models", [])
    for model_id in [m for m in models if (get_model(m) or {}).get("role") == "instance"]:
        instances_mod.delete_instance(model_id)
        removed.append(model_id)
    for model_id in [m for m in models if m not in removed and get_model(m) is not None]:
        record = get_model(model_id) or {}
        if record.get("locked"):
            instances_mod.unlock_base(model_id)
        instances_mod.evict_from_memory(model_id)
        remove_model(model_id, delete_files=True)
        removed.append(model_id)
    for domain_id in manifest.get("domains", []):
        if domains_mod.delete_domain(domain_id):
            removed.append(domain_id)
    for dataset_id in manifest.get("datasets", []):
        if datasets_mod.get_dataset(dataset_id) is not None:
            datasets_mod.remove_dataset(dataset_id)
            removed.append(dataset_id)
    try:
        MANIFEST_PATH.unlink()
    except OSError:
        pass
    _set(status="idle", stage="", stages_done=0, error=None)
    log_event("sample", f"Removed sample workspace ({len(removed)} items)")
    return {"removed": removed}
