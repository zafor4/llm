"""Domain spec validation, declarative tools, runner checks, traces, and the store."""

import copy
import json

import pytest

from src.agent.backends import AgentDecision, BaseAgentLLM, build_planner_prompt, decision_to_json, parse_agent_json
from src.domains.runner import ReferencePlanner, reference_eval, run_task
from src.domains.spec import SpecError, require_valid, validate_spec
from src.domains.templates import starter_spec
from src.domains.tools import build_registry
from src.domains.traces import build_training_texts, split_sample, trace_to_samples
from src.hub import datasets as datasets_mod
from src.hub import domains as domains_mod


@pytest.fixture
def spec():
    return require_valid(starter_spec())


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(domains_mod, "DOMAINS_DIR", tmp_path / "domains")
    monkeypatch.setattr(datasets_mod, "DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(datasets_mod, "DATASETS_REGISTRY_PATH", tmp_path / "hub_datasets.json")
    return tmp_path


# ---- spec -----------------------------------------------------------------

def test_starter_spec_is_valid():
    normalized, errors = validate_spec(starter_spec())
    assert errors == []
    assert len(normalized["tools"]) == 4
    assert len(normalized["tasks"]) == 4


def test_spec_reports_every_problem():
    bad = starter_spec()
    bad["name"] = ""
    bad["tools"][0]["name"] = "Bad Name"
    bad["tools"][1]["handler"]["table"] = "missing_table"
    bad["tasks"][0]["expect"]["tools_called"] = ["no_such_tool"]
    _, errors = validate_spec(bad)
    joined = " | ".join(errors)
    assert "name: required" in joined
    assert "Bad Name" in joined
    assert "missing_table" in joined
    assert "no_such_tool" in joined


def test_spec_rejects_unknown_param_reference():
    bad = starter_spec()
    bad["tools"][0]["handler"]["match"] = {"id": "nope"}
    _, errors = validate_spec(bad)
    assert any("unknown parameter 'nope'" in e for e in errors)


def test_spec_plan_must_finish():
    bad = starter_spec()
    bad["tasks"][0]["reference_plan"] = [{"tool": "get_order", "params": {"order_id": "1001"}}]
    _, errors = validate_spec(bad)
    assert any("must finish" in e for e in errors)


def test_require_valid_raises_spec_error():
    with pytest.raises(SpecError) as exc:
        require_valid({"name": "x"})
    assert any("tools" in e for e in exc.value.errors)


# ---- tools ----------------------------------------------------------------

def test_lookup_and_not_found(spec):
    registry, _ = build_registry(spec)
    ok = registry.execute("get_order", {"order_id": "1001"})
    assert ok.success and json.loads(ok.output)["status"] == "shipped"
    missing = registry.execute("get_order", {"order_id": "9999"})
    assert not missing.success and "NotFound" in missing.error


def test_update_and_create(spec):
    registry, store = build_registry(spec)
    assert registry.execute("cancel_order", {"order_id": "1002"}).success
    assert store.find("orders", {"id": "1002"})[0]["status"] == "cancelled"
    created = registry.execute("create_ticket", {"order_id": "1001", "issue": "late"})
    assert created.success
    assert json.loads(created.output)["id"] == "T-1"
    again = registry.execute("create_ticket", {"order_id": "1002", "issue": "late"})
    assert json.loads(again.output)["id"] == "T-2"


def test_search_matches_all_tokens(spec):
    registry, _ = build_registry(spec)
    hits = json.loads(registry.execute("search_faq", {"query": "returns days"}).output)
    assert [h["topic"] for h in hits] == ["returns"]
    assert json.loads(registry.execute("search_faq", {"query": "warranty"}).output) == []


def test_tool_rejects_bad_parameters(spec):
    registry, _ = build_registry(spec)
    assert "missing required parameter" in registry.execute("get_order", {}).error
    assert "unexpected parameters" in registry.execute("get_order", {"order_id": "1", "extra": 1}).error


def test_runs_do_not_share_state(spec):
    first, store_a = build_registry(spec)
    first.execute("cancel_order", {"order_id": "1002"})
    _, store_b = build_registry(spec)
    assert store_b.find("orders", {"id": "1002"})[0]["status"] == "processing"
    assert spec["fixtures"]["orders"][1]["status"] == "processing"


# ---- runner ---------------------------------------------------------------

def test_reference_plans_solve_the_starter_domain(spec):
    outcome = reference_eval(spec)
    assert outcome["summary"]["pass_rate"] == 1.0, [
        (r["task_id"], [c for c in r["checks"] if not c["passed"]]) for r in outcome["results"] if not r["passed"]
    ]
    assert outcome["summary"]["tasks"] == 4


class _Scripted(BaseAgentLLM):
    def __init__(self, decisions):
        self.decisions = list(decisions)

    def plan_step(self, state, tool_schemas, system_prompt):
        return self.decisions.pop(0)


def test_forbidden_tool_and_state_checks_fail(spec):
    task = next(t for t in spec["tasks"] if t["id"] == "cancel-shipped")
    planner = _Scripted(
        [
            AgentDecision("Cancel it.", "cancel_order", {"order_id": "1001"}),
            AgentDecision("Done.", "", {}, is_finish=True, final_answer="Cancelled."),
        ]
    )
    result = run_task(spec, task, planner)
    failed = {c["name"] for c in result["checks"] if not c["passed"]}
    assert not result["passed"]
    assert "did not call cancel_order" in failed
    assert any(name.startswith("state orders") for name in failed)


def test_budget_exhaustion_is_a_failure(spec):
    task = next(t for t in spec["tasks"] if t["id"] == "status-check")
    looping = _Scripted([AgentDecision("again", "get_order", {"order_id": "1001"}) for _ in range(task["max_steps"])])
    result = run_task(spec, task, looping)
    assert not result["passed"]
    assert result["checks"][0]["name"] == "finished within step budget"
    assert not result["checks"][0]["passed"]


def test_format_error_and_planner_exception_fail_without_crashing(spec):
    task = spec["tasks"][0]
    bad_json = _Scripted([parse_agent_json("not json at all")])
    result = run_task(spec, task, bad_json)
    assert not result["passed"] and result["format_errors"] == 1

    class Boom(BaseAgentLLM):
        def plan_step(self, *a):
            raise RuntimeError("provider down")

    boom = run_task(spec, task, Boom())
    assert not boom["passed"] and "provider down" in boom["planner_error"]


# ---- traces ---------------------------------------------------------------

def test_decision_json_round_trips_through_parser():
    decision = AgentDecision("Look it up.", "get_order", {"order_id": "1001"})
    parsed = parse_agent_json(decision_to_json(decision))
    assert (parsed.tool_name, parsed.tool_params, parsed.is_finish) == ("get_order", {"order_id": "1001"}, False)
    assert not parsed.format_error


def test_trace_samples_use_the_serving_prompt(spec):
    task = next(t for t in spec["tasks"] if t["id"] == "cancel-processing")
    result = run_task(spec, task, ReferencePlanner(task["reference_plan"]))
    samples = trace_to_samples(spec, result)
    assert len(samples) == len(task["reference_plan"])

    from src.domains.tools import tool_schemas

    expected_prompt = build_planner_prompt(spec["system_prompt"], tool_schemas(spec), result["trace"][1]["context"])
    parts = split_sample(samples[1])
    assert parts["prompt"] == expected_prompt
    completion = parse_agent_json(parts["completion"])
    assert completion.tool_name == "cancel_order" and not completion.format_error
    assert "<OBSERVATION source='get_order'>" in parts["prompt"]


def test_only_passing_traces_are_exported(spec):
    good = next(t for t in spec["tasks"] if t["id"] == "status-check")
    ok = run_task(spec, good, ReferencePlanner(good["reference_plan"]))
    bad = run_task(spec, good, _Scripted([AgentDecision("x", "", {}, is_finish=True, final_answer="no idea")]))
    assert build_training_texts(spec, [ok, bad]) == trace_to_samples(spec, ok)
    assert len(build_training_texts(spec, [ok, bad], only_passed=False)) > len(build_training_texts(spec, [ok, bad]))


# ---- store ----------------------------------------------------------------

def test_domain_crud_and_reference_run(isolated):
    created = domains_mod.create_domain(starter_spec())
    domain_id = created["id"]
    assert [d["id"] for d in domains_mod.list_domains()] == [domain_id]

    edited = copy.deepcopy(created["spec"])
    edited["description"] = "changed"
    assert domains_mod.update_domain(domain_id, edited)["description"] == "changed"

    run = domains_mod.run_and_save(domain_id, domains_mod.REFERENCE_PLANNER)
    assert run["summary"]["pass_rate"] == 1.0
    assert domains_mod.get_domain(domain_id)["last_run"]["id"] == run["id"]
    assert domains_mod.list_runs(domain_id)[0]["id"] == run["id"]
    assert domains_mod.get_run(domain_id, run["id"])["results"]

    assert domains_mod.delete_domain(domain_id)
    assert domains_mod.get_domain(domain_id) is None


def test_invalid_domain_is_not_saved(isolated):
    with pytest.raises(SpecError):
        domains_mod.create_domain({"name": "broken"})
    assert domains_mod.list_domains() == []


def test_domain_ids_are_safe(isolated):
    assert domains_mod.get_domain("../etc") is None
    assert domains_mod.get_run("anything", "../x") is None


def test_export_run_creates_agent_dataset(isolated):
    domain = domains_mod.create_domain(starter_spec())
    run = domains_mod.run_and_save(domain["id"], domains_mod.REFERENCE_PLANNER)
    dataset = domains_mod.export_run_to_dataset(domain["id"], run["id"])
    assert dataset["sector"] == "agent"
    assert dataset["sample_count"] == 10  # 2 + 3 + 3 + 2 reference steps
    assert f"domain:{domain['id']}" in dataset["tags"]
    texts = datasets_mod.load_dataset_texts(dataset["id"])
    assert all(t.rstrip().endswith("}") and "Next action JSON:" in t for t in texts)
    assert domains_mod.get_run(domain["id"], run["id"])["exported_dataset"] == dataset["id"]


def test_export_without_passing_traces_is_rejected(isolated):
    domain = domains_mod.create_domain(starter_spec())
    run = domains_mod.run_and_save(domain["id"], domains_mod.REFERENCE_PLANNER, task_ids=["status-check"])
    # mark every result as failed on disk
    path = domains_mod._runs_dir(domain["id"]) / f"{run['id']}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for r in data["results"]:
        r["passed"] = False
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        domains_mod.export_run_to_dataset(domain["id"], run["id"])


# ---- api ------------------------------------------------------------------

def test_domains_api_flow(isolated):
    from fastapi.testclient import TestClient

    from src.api.main import app

    client = TestClient(app)
    template = client.get("/api/domains/template").json()["spec"]
    assert template["tools"]

    bad = client.post("/api/domains/validate", json={"spec": {"name": "x"}}).json()
    assert bad["valid"] is False and bad["errors"]
    assert client.post("/api/domains/validate", json={"spec": template}).json()["valid"] is True

    assert client.post("/api/domains", json={"spec": {"name": "x"}}).status_code == 400
    created = client.post("/api/domains", json={"spec": template}).json()
    domain_id = created["id"]
    assert client.get("/api/domains/job").json()["status"] in {"idle", "completed", "failed", "cancelled"}
    assert client.get(f"/api/domains/{domain_id}").json()["task_count"] == 4
    assert client.get("/api/domains/nope").status_code == 404

    import time

    assert client.post(f"/api/domains/{domain_id}/run", json={"planner": "reference"}).status_code == 200
    for _ in range(100):
        job = client.get("/api/domains/job").json()
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "completed" and job["passed"] == 4

    runs = client.get(f"/api/domains/{domain_id}/runs").json()["runs"]
    assert runs[0]["summary"]["pass_rate"] == 1.0
    exported = client.post(f"/api/domains/{domain_id}/runs/{runs[0]['id']}/export", json={}).json()
    assert exported["dataset"]["sector"] == "agent"
    assert client.delete(f"/api/domains/{domain_id}").json()["success"] is True
