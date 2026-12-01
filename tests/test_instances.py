"""Bases, instances, versions, dataset mixing, resource allocation, and specialization runs."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api.routers import trainer as trainer_mod
from src.hub import activity, datasets as datasets_mod, domains as domains_mod, instances as inst, registry
from src.hub.mixer import mix_corpus
from src.hub.resources import resolve_allocation


# ---- pure helpers ---------------------------------------------------------

def test_mix_corpus_hits_the_requested_share():
    primary = [f"domain {i}" for i in range(80)]
    replay = [f"general {i}" for i in range(500)]
    mixed = mix_corpus(primary, replay, 0.2)
    taken = [m for m in mixed if m.startswith("general")]
    assert len(mixed) == 100 and len(taken) == 20
    assert set(primary) <= set(mixed)
    assert mixed == mix_corpus(primary, replay, 0.2)  # deterministic


def test_mix_corpus_cycles_small_pools_and_validates():
    mixed = mix_corpus(["a"] * 10, ["x", "y"], 0.5)
    assert sum(1 for m in mixed if m in {"x", "y"}) == 10
    assert mix_corpus(["a"], ["x"], 0.0) == ["a"]
    with pytest.raises(ValueError):
        mix_corpus(["a"], ["x"], 1.0)


def test_allocation_is_validated_not_silently_changed():
    cpu = resolve_allocation("cpu", cpu_threads=1, gpu_memory_fraction=0.5, mixed_precision=True)
    assert cpu["device"] == "cpu" and cpu["gpu_memory_fraction"] is None and cpu["mixed_precision"] is False
    with pytest.raises(ValueError):
        resolve_allocation("tpu")
    with pytest.raises(ValueError):
        resolve_allocation("cpu", cpu_threads=0)
    import torch

    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            resolve_allocation("cuda")


# ---- lifecycle ------------------------------------------------------------

@pytest.fixture
def hub(tmp_path, monkeypatch):
    ckpts = tmp_path / "ckpts"
    ckpts.mkdir()
    for module in (registry, inst, trainer_mod):
        monkeypatch.setattr(module, "CHECKPOINTS_DIR", ckpts)
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "hub_registry.json")
    monkeypatch.setattr(trainer_mod, "JOBS_PATH", tmp_path / "jobs.json")
    monkeypatch.setattr(activity, "ACTIVITY_PATH", tmp_path / "activity.json")
    monkeypatch.setattr(datasets_mod, "DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(datasets_mod, "DATASETS_REGISTRY_PATH", tmp_path / "hub_datasets.json")
    monkeypatch.setattr(domains_mod, "DOMAINS_DIR", tmp_path / "domains")
    monkeypatch.setattr(datasets_mod, "ensure_builtin_datasets", lambda: None)
    monkeypatch.setattr(trainer_mod, "ensure_builtin_datasets", lambda: None)

    general = datasets_mod.include_samples(
        name="General", sector="general", samples=[f"The quick brown fox number {i} jumps over the lazy dog." for i in range(40)]
    )
    shop = datasets_mod.include_samples(
        name="Shop", sector="agent", samples=[f"Order {1000 + i} for customer {i} has shipped to the warehouse." for i in range(40)]
    )
    return {"general": general["id"], "shop": shop["id"]}


def _run(req_kwargs, *, allocation=None):
    req = trainer_mod.TrainStartRequest(**req_kwargs)
    if req.instance_id:
        req = req.model_copy(update={"model_name": req.instance_id, "mode": "continue", "base_model": req.instance_id})
    alloc = allocation or trainer_mod._check_request(req)
    trainer_mod._training_worker(req, "job-test", alloc)
    return dict(trainer_mod.TRAIN_STATE)


def _train_base(hub, name="base-a"):
    state = _run(
        {
            "model_name": name, "n_layer": 1, "n_head": 2, "n_embd": 32, "block_size": 32,
            "batch_size": 4, "max_steps": 12, "dataset_ids": [hub["general"]], "device": "cpu",
        }
    )
    assert state["status"] == "COMPLETED", state["error_message"]
    return name


def test_base_to_instance_lifecycle(hub):
    base = _train_base(hub)
    bases = {b["id"]: b for b in inst.list_bases()}
    assert bases[base]["can_replicate"] and not bases[base]["locked"]
    assert registry.get_model(base)["role"] == "base"

    created = inst.create_instance(base, "shop-expert", domain_label="E-commerce")
    assert created["version"] == 1 and created["base_id"] == base
    assert inst.is_locked(base)
    assert inst.verify_base(base)["intact"]
    assert inst.weights_sha1("shop-expert") == inst.weights_sha1(base)
    base_sha = inst.weights_sha1(base)

    state = _run(
        {
            "instance_id": "shop-expert", "dataset_ids": [hub["shop"]], "replay_dataset_id": hub["general"],
            "replay_ratio": 0.3, "max_steps": 12, "batch_size": 4, "learning_rate": 0.002, "device": "cpu",
        }
    )
    assert state["status"] == "COMPLETED", state["error_message"]
    assert state["replay"]["samples"] > 0
    after = inst.get_instance("shop-expert")
    assert after["version"] == 2 and len(after["versions"]) == 2
    metrics = after["versions"][-1]["metrics"]
    for key in ("domain_ppl_before", "domain_ppl_after", "reference_ppl_before", "reference_ppl_after", "retention_ratio"):
        assert metrics[key] is not None, key
    assert metrics["domain_ppl_after"] < metrics["domain_ppl_before"]  # it learned the domain
    assert after["versions"][-1]["datasets"] == [hub["shop"]]
    assert state["allocation"]["device"] == "cpu"

    assert inst.verify_base(base)["intact"] and inst.weights_sha1(base) == base_sha  # base untouched
    assert inst.weights_sha1("shop-expert") != base_sha

    rolled = inst.rollback("shop-expert", 1)
    assert rolled["version"] == 1
    assert inst.weights_sha1("shop-expert") == base_sha
    again = inst.rollback("shop-expert", 2)  # roll forward still works
    assert again["version"] == 2 and inst.weights_sha1("shop-expert") != base_sha
    with pytest.raises(inst.InstanceError):
        inst.rollback("shop-expert", 2)


def test_cancelled_specialization_leaves_instance_unchanged(hub, monkeypatch):
    base = _train_base(hub)
    inst.create_instance(base, "cancel-me", domain_label="LMS")
    before = inst.weights_sha1("cancel-me")

    original = trainer_mod._apply_log

    def cancel_after_first(log):
        original(log)
        trainer_mod.TRAIN_STATE["cancel_requested"] = True

    monkeypatch.setattr(trainer_mod, "_apply_log", cancel_after_first)
    state = _run({"instance_id": "cancel-me", "dataset_ids": [hub["shop"]], "max_steps": 30, "batch_size": 4, "device": "cpu"})
    assert state["status"] == "CANCELLED"
    after = inst.get_instance("cancel-me")
    assert after["version"] == 1 and len(after["versions"]) == 1
    assert inst.weights_sha1("cancel-me") == before


def test_failed_run_restores_the_instance(hub, monkeypatch):
    base = _train_base(hub)
    inst.create_instance(base, "fails", domain_label="LMS")
    before = inst.weights_sha1("fails")

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(trainer_mod.GPTTrainer, "train", boom)
    state = _run({"instance_id": "fails", "dataset_ids": [hub["shop"]], "max_steps": 10, "batch_size": 4, "device": "cpu"})
    assert state["status"] == "ERROR" and "disk full" in state["error_message"]
    assert inst.weights_sha1("fails") == before and inst.get_instance("fails")["version"] == 1


def test_lock_rules_protect_the_base(hub):
    base = _train_base(hub)
    inst.create_instance(base, "dep-1", domain_label="A")

    for kwargs in (
        {"model_name": base, "mode": "continue", "base_model": base, "dataset_ids": [hub["shop"]], "device": "cpu"},
        {"model_name": "dep-1", "mode": "continue", "base_model": base, "dataset_ids": [hub["shop"]], "device": "cpu"},
        {"model_name": base, "mode": "scratch", "dataset_ids": [hub["shop"]], "device": "cpu"},
    ):
        with pytest.raises(HTTPException) as exc:
            trainer_mod._check_request(trainer_mod.TrainStartRequest(**kwargs))
        assert exc.value.status_code == 400

    with pytest.raises(inst.InstanceError):
        inst.unlock_base(base)  # has an instance
    inst.delete_instance("dep-1")
    assert not inst.unlock_base(base)["locked"]


def test_instance_creation_is_validated(hub):
    base = _train_base(hub)
    with pytest.raises(inst.InstanceError):
        inst.create_instance(base, "bad name!", domain_label="x")
    with pytest.raises(inst.InstanceError):
        inst.create_instance(base, "no-domain")
    with pytest.raises(inst.InstanceError):
        inst.create_instance(base, "x1", domain_id="missing-domain")
    with pytest.raises(inst.InstanceError):
        inst.create_instance(base, base, domain_label="x")  # name taken
    with pytest.raises(inst.InstanceError):
        inst.create_instance("nope", "x2", domain_label="x")


def test_remote_models_cannot_be_replicated_yet(hub):
    registry.upsert_model({"id": "hf-demo", "name": "demo", "provider": "huggingface", "kind": "huggingface", "origin": "x/y"})
    row = next(b for b in inst.list_bases() if b["id"] == "hf-demo")
    assert not row["can_replicate"] and "adapter" in row["reason"]
    with pytest.raises(inst.InstanceError):
        inst.create_instance("hf-demo", "hf-copy", domain_label="x")


def test_instance_can_link_to_a_domain(hub):
    from src.domains.templates import starter_spec

    domain = domains_mod.create_domain(starter_spec())
    base = _train_base(hub)
    created = inst.create_instance(base, "support-expert", domain_id=domain["id"])
    assert created["domain_name"] == domain["name"] and created["domain_label"] == domain["name"]


# ---- api ------------------------------------------------------------------

def test_instances_api(hub):
    from src.api.main import app

    base = _train_base(hub)
    client = TestClient(app)
    assert client.get("/api/resources/allocation").json()["devices"][0] == "auto"
    assert any(b["id"] == base for b in client.get("/api/instances/bases").json()["bases"])

    assert client.post("/api/instances", json={"base_id": base, "name": "api-inst"}).status_code == 400
    created = client.post("/api/instances", json={"base_id": base, "name": "api-inst", "domain_label": "Retail"})
    assert created.status_code == 200 and created.json()["version"] == 1
    assert client.get("/api/instances").json()["instances"][0]["id"] == "api-inst"
    assert client.get("/api/instances/nope").status_code == 404
    assert client.get(f"/api/instances/bases/{base}/verify").json()["intact"] is True

    bad = client.post("/api/instances/api-inst/train", json={"dataset_ids": ["missing"], "device": "cpu"})
    assert bad.status_code == 400
    bad = client.post("/api/instances/api-inst/train", json={"dataset_ids": [hub["shop"]], "replay_ratio": 0.3, "device": "cpu"})
    assert bad.status_code == 400 and "replay" in bad.json()["detail"].lower()
    assert client.post("/api/instances/api-inst/rollback", json={"version": 1}).status_code == 400

    assert client.delete(f"/api/models/{base}").status_code == 400  # instance depends on it
    assert client.delete("/api/instances/api-inst").json()["success"] is True
    assert client.get("/api/instances").json()["instances"] == []


# ---- sample workspace -----------------------------------------------------

def test_sample_workspace_builds_removes_and_spares_your_data(hub, tmp_path, monkeypatch):
    from src.hub import sample

    monkeypatch.setattr(sample, "MANIFEST_PATH", tmp_path / "sample_manifest.json")
    sample.STATUS.update({"status": "idle", "stage": "", "stages_done": 0, "error": None})

    sample._run()
    assert sample.STATUS["status"] == "completed", sample.STATUS["error"]

    instance = inst.get_instance("sample-shop-assistant")
    assert instance["version"] == 3 and instance["base_id"] == "sample-base"
    assert inst.is_locked("sample-base") and inst.verify_base("sample-base")["intact"]
    for version in instance["versions"][1:]:
        assert version["metrics"]["domain_ppl_after"] is not None
        assert version["metrics"]["retention_ratio"] is not None
    for dataset_id in ("sample-general", "sample-chat", "sample-shop", "sample-agent-traces"):
        assert datasets_mod.get_dataset(dataset_id) is not None
    assert datasets_mod.get_dataset("sample-agent-traces")["sector"] == "agent"
    assert instance["domain_id"] and domains_mod.get_domain(instance["domain_id"])["last_run"]

    sample._run()  # running it again changes nothing
    assert inst.get_instance("sample-shop-assistant")["version"] == 3
    assert len(domains_mod.list_domains()) == 1

    removed = sample.remove()["removed"]
    assert "sample-shop-assistant" in removed and "sample-base" in removed
    assert inst.get_instance("sample-shop-assistant") is None and registry.get_model("sample-base") is None
    assert domains_mod.list_domains() == []
    assert datasets_mod.get_dataset("sample-shop") is None
    assert datasets_mod.get_dataset(hub["general"]) is not None  # not part of the sample


def test_registry_survives_concurrent_writers_and_readers(hub):
    import threading

    stop = threading.Event()

    def reader():
        while not stop.is_set():
            registry.sync_registry()

    def writer(prefix):
        for i in range(25):
            registry.upsert_model({"id": f"{prefix}-{i}", "name": f"{prefix}-{i}", "provider": "ollama", "kind": "ollama"})

    readers = [threading.Thread(target=reader) for _ in range(3)]
    writers = [threading.Thread(target=writer, args=(p,)) for p in ("a", "b", "c")]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()

    ids = {m["id"] for m in registry.list_models()}
    assert {f"{p}-{i}" for p in ("a", "b", "c") for i in range(25)} <= ids
