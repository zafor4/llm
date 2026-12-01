# Architecture

Intelligence Hub is a **control plane** around models you train here and models you include (Hugging Face, Ollama). The React UI is a workshop. Other apps should use the OpenAI-compatible `/v1` gateway.

```
Browser (Vite, port 3000)
    proxies /api, /v1, /results
            │
            ▼
FastAPI (port 8000)
    routers: dashboard, models, instances, datasets, domains, resources,
             trainer, chat, agent, gateway, benchmarks, tests
            │
            ▼
Hub core
    registry   catalog of local + remote models
    datasets   include / normalize / load samples
    runtime    load, activate, generate
    resources  host snapshot + memory assignment
    keys       gateway secrets
            │
     ┌──────┼──────────────┐
     ▼      ▼              ▼
 SmallGPT  HF Transformers  Ollama HTTP
 (train +  (inference)      (inference)
  infer)
```

---

## Layers

### UI (`frontend/`)

Single-page app. Pages map 1:1 to workshop jobs: Home, Models, Instances, Datasets, Domains, Resources, Train, Try (a playground for any model or instance: chat, complete, compare, practice tasks, domain check), Connect, Health.

Shared pieces: `DatasetPicker` (multi-dataset selection) and `ResourceAllocation` (device, threads, GPU share) are used by both Train and Instances.

Global state in `App.jsx`: active page, active model, catalog, resource vitals. Vite proxies API calls to `127.0.0.1:8000` so the browser stays same-origin.

### API (`src/api/`)

`src/api/main.py` mounts routers and `/results` as static files. On startup it syncs the model registry, ensures the built-in dataset exists, and loads a default local checkpoint if one is present.

### Hub (`src/hub/`)

| Module | Role |
|---|---|
| `paths.py` | `results/` locations (checkpoints, datasets, jobs, keys, activity) |
| `registry.py` | Persist catalog; scan local checkpoint folders |
| `datasets.py` | Dataset library; write `samples.jsonl`; load texts for training |
| `domains.py` | Domain store, eval runs, background job, trace export to a dataset |
| `instances.py` | Base locking (weight fingerprint), instance creation, version snapshots, rollback |
| `mixer.py` | Blend domain data with replay data to a target share |
| `runtime.py` | In-memory engines; `generate_text`; chat prompt format |
| `resources.py` | Device + RAM/VRAM snapshot; validate and apply a per-job allocation |
| `providers.py` | Ollama ping / generate |
| `keys.py` | Issue and check gateway keys |
| `activity.py` | Append-only event log |

### Training (`src/training/`, `src/data/`, `src/model/`)

- **SmallGPT** — Pre-LN causal Transformer, SDPA attention, optional weight tying (`src/model/`).
- **Ingest** — `src/data/ingest.py` turns files into a list of strings. New modalities can add parsers without changing the trainer’s load path.
- **Dataset** — `CausalLMDataset` slices token ids into next-token blocks.
- **Trainer** — AdamW + cosine warmup. One background thread. Checkpoints: `results/checkpoints/<name>/best_model.pt` and `final_model.pt`.

Scratch training builds a new `GPTConfig`. Continue/improve loads an existing checkpoint and ignores the size fields from the request.

### Bases and instances (`src/hub/instances.py`, `src/api/routers/instances.py`)

The model catalog distinguishes a model’s **role**: every trained model is a `base`; a replica made for a domain is an `instance`.

```
base (locked, sha1 recorded) ──copy──► instance v1 ──train──► v2 ──train──► v3
                                          └── versions/v1/, v2/ … hold restorable snapshots
```

- **Lock.** Creating an instance locks its base and stores a SHA-1 of the served weight file. `verify` recomputes it. The trainer refuses any job whose output name is a locked base or an instance.
- **Replica.** For SmallGPT the instance is a full copy under `results/checkpoints/<instance>/`, so the runtime, gateway and chat load it like any other local model. Lineage lives only in the registry (`registry.py` preserves `role`, `locked`, `lock`, `instance` across checkpoint rescans).
- **Specialization.** It is the trainer’s continue mode applied in place to the instance, wrapped in a transaction: snapshot the live weights, train, then either commit a new version (cancel or error restores the snapshot and adds nothing).
- **Measurement.** Before and after, the job scores held-out *domain* data and held-out *reference* data (the replay dataset, or the dataset the base was trained on) using the same function, so the numbers are comparable. The domain split is taken before replay data is mixed in.
- **Allocation.** `resolve_allocation` validates device, CPU threads, GPU memory share and precision; `applied_allocation` sets and then restores torch’s thread count and GPU memory fraction for the job.

Not built: instances of Hugging Face or Ollama models (needs an adapter, such as LoRA, on top of a frozen base), a job queue, and serving one base with several adapters swapped in.

### Agent (`src/agent/`, `src/tools/`, `src/safety/`)

Reason–act–verify loop in a `WorkspaceSandbox`. Planners:

- **Oracle** — scripted decisions for built-in benchmark tasks (default for those tasks).
- **Hub runtime** — the active model plans when planner is `active` / `hub` (needs a model that can follow the JSON tool protocol; instruct models are the realistic choice).

### Domains (`src/domains/`)

Declarative, code-free description of a domain's agent behaviour.

| Module | Role |
|---|---|
| `spec.py` | Validate and normalize a spec; reports every error at once |
| `tools.py` | Build real `BaseTool`s from declarative handlers (`lookup`, `search`, `update`, `create`, `static`) over a per-run copy of the fixtures |
| `runner.py` | Run a task with any planner, evaluate expectations, record a trace per step; `ReferencePlanner` replays gold plans |
| `traces.py` | Turn passing traces into training samples |
| `templates.py` | Starter spec |

Training and serving share one prompt. `build_planner_prompt` in `src/agent/backends.py` builds the text `HubRuntimePlanner` sends to a model, and `traces.py` uses the same function plus `decision_to_json` for the completion. A model trained on exported traces therefore sees at run time what it saw in training.

Design rules: a task passes only if it finishes within budget, has no format errors, and meets every check. Each run starts from fresh fixtures. Tool errors are returned as observations, not raised.

Not built yet: locking a trained base model, per-domain instances (adapters over a base), and training that updates an instance. Those would sit on top of this layer.

---

## Data on disk

All durable hub state lives under `results/`:

| Path | Contents |
|---|---|
| `checkpoints/<name>/` | Local SmallGPT weights + `training_history.json` (a base or an instance) |
| `checkpoints/<instance>/versions/vN/` | Restorable weight snapshots of an instance |
| `datasets/<id>/` | `samples.jsonl` and optional original file |
| `hub_registry.json` | Model catalog (local + HF + Ollama), including base lock state and instance lineage |
| `hub_datasets.json` | Dataset catalog |
| `domains/<id>/domain.json` | Domain spec and last-run summary |
| `domains/<id>/runs/<run>.json` | One eval run with traces (last 30 kept) |
| `training_jobs.json` | Recent train jobs |
| `hub_activity.json` | Event log |
| `api_keys.json` | Gateway keys |
| `bpe_500.json` | Default local tokenizer |

---

## Request path: chat

1. UI posts `{ message, history, … }` to `POST /api/chat`.
2. Runtime formats `System` / `User` / `Assistant:` the same way conversation datasets are stored.
3. The **active** (or requested) engine generates: SmallGPT, Hugging Face, or Ollama.
4. The playground and `/v1/chat/completions` share this path.

---

## What this is not

- Not a hosted multi-tenant SaaS.
- Not a fine-tune service for Hugging Face or Ollama weights.
- Not an always-correct autonomous SWE agent; practice tasks are oracle-backed unless you attach an instruct model and choose the live planner.
- Chat quality is a property of the **model and dataset**, not of the UI.
