# API reference

Base URL when running locally: `http://127.0.0.1:8000`.

The Vite UI proxies `/api`, `/v1`, and `/results` to that host, so the browser can call the same paths on `http://localhost:3000`.

Interactive schema: `http://127.0.0.1:8000/docs`.

---

## Service

### `GET /`

```json
{
  "platform": "Intelligence Hub",
  "status": "ONLINE",
  "version": "3.0.0",
  "docs_url": "/docs",
  "hub": "/api/dashboard/overview",
  "openai_compat": "/v1/chat/completions"
}
```

---

## Dashboard

### `GET /api/dashboard/vitals`

Host snapshot plus hub counts: CUDA, VRAM, RAM, CPU, registered models, datasets, loaded count, active model, training status.

### `GET /api/dashboard/overview`

Vitals, catalog, datasets, loaded engines, current training state, recent jobs, recent activity.

---

## Models

### `GET /api/models`  (`/`, `/list` also work)

Returns `models`, `loaded_models`, `active_model`.

Each catalog row includes `id`, `provider` (`local` | `huggingface` | `ollama`), `is_active`, `is_loaded`, and metrics when known.

### `POST /api/models/load`

```json
{ "model_name": "GPT-Mini-256", "activate": true }
```

### `POST /api/models/unload`

```json
{ "model_name": "GPT-Mini-256" }
```

### `POST /api/models/activate`

```json
{ "model_name": "GPT-Mini-256" }
```

### `POST /api/models/import/huggingface`

```json
{ "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "name": null, "load_now": false }
```

Registers the repo. Set `load_now` true only if you want weights downloaded immediately.

### `POST /api/models/import/ollama`

```json
{ "model_name": "qwen2.5:0.5b", "host": "http://127.0.0.1:11434", "load_now": true }
```

Fails if Ollama is down or the tag is not pulled.

### `GET /api/models/providers/ollama?host=http://127.0.0.1:11434`

Connectivity probe and tag list.

### `PATCH /api/models/{model_id}`

`name`, `notes`, `tags`.

### `DELETE /api/models/{model_id}?delete_files=false`

Removes the catalog row. `delete_files=true` also deletes a **local** checkpoint folder.

---

## Datasets

### `GET /api/datasets`

`{ "datasets": [...], "sectors": ["general", "language", "code", "chat", "agent"] }`

### `GET /api/datasets/{id}`

Metadata, preview, sample count, `used_by`.

### `GET /api/datasets/{id}/samples?offset=0&limit=20`

Paginated raw texts (limit capped at 100).

### `POST /api/datasets/include`

Paste text into the library.

```json
{
  "name": "Support chats",
  "text": "User: hi\nAssistant:\nHello.\n\nUser: bye\nAssistant:\nGoodbye.",
  "sector": "chat",
  "notes": "",
  "tags": [],
  "format_hint": "auto",
  "split": "auto",
  "filename": "pasted.txt"
}
```

`split`: `auto` | `blank_line` | `line` | `whole`.

### `POST /api/datasets/include-path`

```json
{
  "name": "Mixed folder",
  "path": "C:\\\\data\\\\corpus",
  "sector": "language",
  "notes": "",
  "split": "auto"
}
```

A folder merges every `.txt`, `.md`, `.json`, `.jsonl`, `.csv`, `.tsv` file.

### `POST /api/datasets/upload`

`multipart/form-data`: `file` (required), `name`, `sector`, `notes`, `format_hint`, `split`. Max 80 MB. Needs `python-multipart` installed.

### `PATCH /api/datasets/{id}`

`name`, `notes`, `tags`, `sector`.

### `DELETE /api/datasets/{id}`

Built-in dataset cannot be deleted.

---

## Instances

A **base** is a trained model kept stable. An **instance** is a replica of a base, specialized for one domain. Creating an instance locks its base and records a SHA-1 of the base weights. Training an instance never touches the base.

Instances of SmallGPT bases are full copies of the weights. Hugging Face and Ollama models appear as bases but cannot be replicated yet (they need an adapter backend).

Errors return `400` with a plain message.

### `GET /api/instances/bases`

Every non-instance model: `locked`, `lock`, `instance_count`, `can_replicate`, and `reason` when it cannot be replicated.

### `POST /api/instances/bases/{id}/lock` · `POST /api/instances/bases/{id}/unlock` · `GET /api/instances/bases/{id}/verify`

Lock records the weight fingerprint. Unlock is refused while instances depend on the base. Verify returns `{ "locked", "intact", "expected", "actual" }`.

### `POST /api/instances`

```json
{ "base_id": "GPT-Mini-256", "name": "shop-assistant", "domain_id": "", "domain_label": "E-commerce", "notes": "" }
```

Give a `domain_id` (a saved domain) or a `domain_label`. Copies the weights, locks the base, and starts at version 1.

### `GET /api/instances` · `GET /api/instances/{id}` · `PATCH /api/instances/{id}` · `DELETE /api/instances/{id}`

An instance has `base_id`, `domain_id`, `domain_label`, `version`, and `versions` (each with `note`, `datasets`, `steps`, `replay`, `allocation`, `metrics`, and `snapshot`, which says whether its weights can be restored). `?base_id=` filters the list.

### `POST /api/instances/{id}/train`

```json
{
  "dataset_ids": ["shop-data"],
  "replay_dataset_id": "builtin-code-algorithms",
  "replay_ratio": 0.25,
  "max_steps": 100,
  "learning_rate": 0.0002,
  "batch_size": 16,
  "device": "auto",
  "cpu_threads": null,
  "gpu_memory_fraction": null,
  "mixed_precision": null
}
```

Starts a specialization job (one job at a time, shared with `/api/trainer`). The live weights are snapshotted first. If the run is cancelled or fails, the snapshot is restored and no version is added. If it finishes, a new version is recorded with:

| Metric | Meaning |
|---|---|
| `domain_ppl_before` / `domain_ppl_after` | Perplexity on held-out domain data (lower is better) |
| `reference_ppl_before` / `reference_ppl_after` | Perplexity on held-out replay data, or on the dataset the base was trained on when no replay dataset is given |
| `retention_ratio` | `reference_ppl_after / reference_ppl_before`. Near 1 means old skills were kept; much higher means forgetting |

### `POST /api/instances/{id}/rollback`

```json
{ "version": 1 }
```

Makes an earlier version live. The version you leave is saved, so you can switch forward again.

---

## Domains

A domain is a JSON spec: `name`, `description`, `system_prompt`, `fixtures` (in-memory tables), `tools` (declarative handlers), and `tasks` (goal, `expect` checks, optional `reference_plan`). No code runs: tool handlers only read and change a per-run copy of the fixtures.

Invalid specs return `400` with `detail: { "message", "errors": [...] }`; every problem found is listed.

### `GET /api/domains`

`{ "domains": [...], "reference_planner": "reference" }`. Each item has `id`, `name`, `description`, `tool_count`, `task_count`, `tasks_with_plan`, `spec_hash`, `last_run`.

### `GET /api/domains/template`

`{ "spec": {...} }` — a working starter spec (support desk).

### `POST /api/domains/validate`

`{ "spec": {...} }` → `{ "valid": bool, "errors": [...], "spec": normalized | null }`. Saves nothing.

### `POST /api/domains` · `GET /api/domains/{id}` · `PUT /api/domains/{id}` · `DELETE /api/domains/{id}`

Body for create and update: `{ "spec": {...} }`. Delete removes the domain and its runs.

### `POST /api/domains/{id}/run`

```json
{ "planner": "reference", "task_ids": null }
```

Starts a background run (one at a time; `409` if busy). `planner` is `reference` (replays each task's `reference_plan`) or any model id from `/api/models/list`, which plans through the hub runtime with the same prompt the Tasks page uses.

### `GET /api/domains/job` · `POST /api/domains/job/cancel`

Job state: `status` (`idle` | `running` | `completed` | `cancelled` | `failed`), `done`, `total`, `passed`, `run_id`, `error`.

### `GET /api/domains/{id}/runs` · `GET /api/domains/{id}/runs/{run_id}`

Run list, or one run with per-task `checks`, metrics, and the step-by-step `trace`. The summary has `pass_rate`, `tool_success_rate`, `format_error_rate`, `avg_steps`. The last 30 runs are kept.

### `POST /api/domains/{id}/runs/{run_id}/export`

```json
{ "only_passed": true, "name": "" }
```

Saves the run's traces as a dataset with sector `agent`. Each step is one sample: the exact planner prompt followed by the decision JSON. Returns `{ "dataset": {...} }`; attach it on the Train page.

---

## Sample workspace

Small, real example data so every page has something to show. Everything it creates is listed in `results/sample_manifest.json`, and removal touches only those items.

### `GET /api/sample`
`{ "status": "idle|running|completed|failed", "stage", "stages_done", "stages_total", "error", "present" }`.

### `POST /api/sample/load`
Starts a background build (about 20 to 30 seconds on CPU): datasets `sample-general`, `sample-chat`, `sample-shop`, `sample-agent-traces`; the domain `sample-support-desk` with a saved run; a tiny base `sample-base`; and the instance `sample-shop-assistant` specialized twice (3 versions, with before/after scores). Running it again only fills in what is missing. Returns the status, or `409` if a build or a training job is already running.

### `DELETE /api/sample`
Removes the instance, then the base (unlocking it first), the domain, and the datasets, but only those the sample created. Returns `{ "removed": [...] }`.

---

## Resources

### `GET /api/resources`

`host` snapshot, `assigned` (in memory), `available` (library but not loaded), `active_model`, training slice.

### `GET /api/resources/allocation`

What a job may be given on this machine: `devices`, `cpu_count`, `vram_total_mb`, and `defaults`. The Train and Instances pages read this to build their resource panel.

### `POST /api/resources/include`

```json
{ "model_name": "GPT-Mini-256", "activate": false }
```

### `POST /api/resources/release`

```json
{ "model_name": "GPT-Mini-256" }
```

### `POST /api/resources/release-all`

### `POST /api/resources/activate`

```json
{ "model_name": "GPT-Mini-256" }
```

### `POST /api/resources/free-cache`

---

## Trainer

One job at a time.

### `POST /api/trainer/start`

```json
{
  "model_name": "My-First-Model",
  "mode": "scratch",
  "base_model": null,
  "n_layer": 4,
  "n_head": 4,
  "n_embd": 192,
  "block_size": 128,
  "learning_rate": 0.0005,
  "batch_size": 16,
  "max_steps": 100,
  "dataset_ids": ["builtin-code-algorithms"],
  "replay_dataset_id": null,
  "replay_ratio": 0.0,
  "device": "auto",
  "cpu_threads": null,
  "gpu_memory_fraction": null,
  "mixed_precision": null
}
```

| Field | Notes |
|---|---|
| `mode` | `scratch` or `continue` |
| `base_model` | Required when `mode` is `continue` (local checkpoint name) |
| `dataset_ids` | One or more library ids, blended into one corpus. `dataset_id` (single) and `corpus_text` still work. With none given, the built-in code set is used |
| `replay_dataset_id`, `replay_ratio` | Blend this dataset in so it makes up `replay_ratio` (0 to below 1) of the training corpus. A `replay_ratio` above 0 needs a replay dataset |
| `device` | `auto`, `cpu`, or `cuda`. Asking for `cuda` without a GPU is a `400`, never a silent fallback |
| `cpu_threads` | 1 to the machine's CPU count |
| `gpu_memory_fraction` | 0.1 to 1.0 cap on this process's GPU memory (CUDA only) |
| `mixed_precision` | `null` = automatic (on for CUDA) |
| `n_layer` / `n_head` / `n_embd` / `block_size` | Used only for scratch jobs |

Start-time checks return `400`: unknown datasets, bad allocation, a name that is a **locked base** or an **instance**, and a scratch job whose name already exists.

Only **local SmallGPT** is trained. A finished job is a **base** in the model catalog.

### `POST /api/trainer/cancel`

### `GET /api/trainer/status`

Live telemetry: step, losses, perplexity, tokens/sec, VRAM, `dataset_ids`, `replay`, `allocation` (what was actually used), `instance_id`, `metrics` (instance runs), `error_message`.

### `GET /api/trainer/jobs`

Recent jobs, newest first.

---

## Chat (playground)

### `POST /api/chat`  or  `POST /api/chat/generate`

```json
{
  "message": "hi",
  "history": [{ "role": "user", "content": "hello" }, { "role": "assistant", "content": "Hi." }],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 64,
  "system_prompt": null,
  "model": null,
  "raw": false
}
```

`model` optional; default is the active engine. A model named here is loaded on demand **without** becoming the active one, so testing a model on the Try page never changes what Chat, Tasks, or `/v1` use.

`raw: true` sends `message` exactly as written: no chat template, no history. Used by Try → Complete and by Compare → Raw continuation.

```json
{
  "role": "assistant",
  "content": "…",
  "latency_sec": 0.12,
  "tokens_generated": 64,
  "model_used": "GPT-Mini-256",
  "provider": "local"
}
```

If nothing is loaded, the handler returns a plain message instead of 500.

---

## Agent (playground)

### `GET /api/agent/tasks`

Built-in benchmark tasks: `task_id`, `name`, `category`, `goal`.

### `POST /api/agent/run`

```json
{
  "goal": "",
  "task_id": "TASK_01",
  "mode": "verified",
  "max_steps": 8,
  "planner": "auto",
  "model": null
}
```

`planner`: `auto` | `oracle` | `active` | `hub`.  
`auto` + a known `task_id` uses the built-in practice plan. `hub` (or `active`) lets `model` plan each step; the model loads on demand and does not become active.

---

## OpenAI-compatible gateway

### `GET /v1/models`

OpenAI list shape. `id` is the hub catalog id.

### `POST /v1/chat/completions`

```json
{
  "model": "GPT-Mini-256",
  "messages": [
    { "role": "system", "content": "Be brief." },
    { "role": "user", "content": "hi" }
  ],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 128
}
```

`model` optional → active model. Streaming is accepted in the body but not implemented; the reply is a single completion.

**Auth:** if the request has no `Authorization` header, it is allowed (local default). If it sends `Bearer …`, the token must match a key from Connect.

### `GET /api/gateway/status`

Base URL, active model, loaded models, key previews.

### `POST /api/gateway/keys`

```json
{ "label": "website" }
```

Returns the full secret once. Store it.

### `DELETE /api/gateway/keys/{key_id}`

---

## Health

### `GET /api/benchmarks/results`

Rows from `results/agent_benchmark_results.csv`, or `[]`.

### `GET /api/benchmarks/scaling-experiments`

`lm_experiments` and `tokenizer_experiments` JSON from `results/`.

### `POST /api/tests/run`

Runs `pytest tests/ -v` with a 30s timeout. Returns `success`, `exit_code`, `output`.
