# Using Intelligence Hub

This is a local workshop. You include models and datasets, train local checkpoints, watch this machine’s memory, and try the result on **Try** (chat or practice tasks), or in another app via `/v1`.

Open **http://localhost:3000** after both the API (port 8000) and the UI (port 3000) are running. See [DEPLOYMENT.md](DEPLOYMENT.md) for install steps.

---

## Want to see it with data first?

On **Home** (or the empty Instances and Domains pages) press **Load sample data**. In about half a minute it adds four small datasets, a support-desk domain with a saved run, a tiny base model, and an instance of that base specialized twice, so you can see versions, rollback, and before/after scores. The models are tiny, so their text quality is poor; the point is to see how each page looks and works. **Remove sample data** deletes only what the sample created.

---

## How the pieces fit

```
Datasets ──► Train a base ──► Base (stable, locked)
                                   │  replicate
                                   ▼
Datasets + Domain ───────────► Instance (domain expert, versioned)
```

1. **Datasets** hold any training data. Every job can blend several of them.
2. **Train** builds a **base**: a model made from scratch or continued from another. It is kept stable.
3. **Instances** are replicas of a base. Each one is specialized for a domain and keeps numbered versions.
4. **Domains** describe a field's tools and practice tasks, so an instance can be measured, not just trained.
5. **Resources** are chosen per job: device, CPU threads, GPU memory share, batch size.

---

## Three states of a model

| State | Meaning |
|---|---|
| **In the library** | Listed under Models. Local checkpoints live in `results/checkpoints/`. Hugging Face and Ollama entries are registered here too. |
| **In memory** | Loaded so it can answer. Uses RAM and, if present, GPU. Manage this on **Resources**. |
| **In use (active)** | Connect and `/v1` go through this one until you change it. Try starts on it, but testing another model there does not change it. |

**Use this** on Models loads it and makes it active. **Unload** (Models) or **Release** (Resources) frees its memory.

---

## Include a model

**Models → Add a model**

- **Hugging Face** — paste a repo id such as `Qwen/Qwen2.5-0.5B-Instruct`. That adds it to the library. Then **Use this** when you want it in memory. First load downloads weights.
- **Ollama** — Ollama must already be running. **Check** the host, then add a tag you have pulled (for example `qwen2.5:0.5b`).

Local SmallGPT checkpoints appear automatically when `best_model.pt` or `final_model.pt` exists under `results/checkpoints/<name>/`.

---

## Include a dataset

**Datasets → Include a dataset**

You can paste text, upload a file, or point at a file or folder on this computer.

| Accepted | Notes |
|---|---|
| `.txt`, `.md` | Split by blank lines, one line per example, or as one long document |
| `.jsonl`, `.json` | `text`, chat `messages`, `prompt`/`completion`, or `instruction`/`output` |
| `.csv`, `.tsv` | Same field names as columns |
| Folder | Every supported file inside it is merged |

Mark the **kind** so later sectors can stay separate: General, Language, Code, Conversation, Agent traces.

Included data is stored under `results/datasets/<id>/samples.jsonl`. **Train with this** opens Train with that dataset selected.

The library always has **Built-in code algorithms**. Use your own data when you care about the topic.

---

## Domains

**Domains** is where you describe a field (shop support, a course platform, anything) and measure how well a model works in it.

A domain holds:

- **Tools** the agent may call, for example `get_order` or `cancel_order`. They run against sample data kept in memory, so nothing outside the run is touched.
- **Tasks**: a goal plus what must be true for it to pass (which tools were called or avoided, what the answer must mention, what the data must look like afterwards).
- **Reference plans** (optional): the correct sequence of steps for a task.

**New domain** opens a working example you can edit. **Check** lists every problem in the spec before saving.

On the **Evaluate** tab, run the tasks with **Reference plans** to prove the tasks can be solved, or pick a model to see how it does. You get a pass rate, how often tools worked, how often the model broke the JSON format, and every step it took.

**Save passing attempts as a dataset** turns the successful runs into an *Agent traces* dataset. Use it on the Train page.

Limits to know about:

- A model must answer in the JSON action format. Very small models usually fail this, and the score shows it.
- Agent prompts are long, so a SmallGPT checkpoint with a short context cannot read them. Reference plans and Hugging Face or Ollama models are the realistic players today.
- Link a domain to an instance on the Instances page. Training the instance is covered below.

---

## Train a base model

**Train** only trains **SmallGPT** (this hub’s compact Transformer). It does not fine-tune Hugging Face or Ollama weights.

1. **New model** — pick size (extra settings) and a name for the result.
2. **Improve one I have** — start from a local checkpoint. The result is saved as a **new** base; the one you started from is not changed.
3. Tick one or more **datasets**. Several are blended into one training set.
4. Set **resources for this job** (see below), then start. Watch step, validation perplexity, and speed. **Stop** cancels the run.

The finished model is a **base**. A name that already exists, or that belongs to a locked base or an instance, is refused so nothing stable is overwritten.

### Resources for a job

| Setting | What it does |
|---|---|
| Run on | Automatic, CPU, or GPU. Choosing GPU on a machine without one is an error, not a silent switch to CPU |
| Batch size | Larger uses more memory and trains faster per step |
| CPU threads | Limits how many CPU threads the job may use, so the rest of the machine stays responsive |
| GPU memory share | Caps how much GPU memory the job may take, leaving room for loaded models |
| Mixed precision | Faster maths on a GPU |

Limits apply for the length of the job and are released afterwards. Only one training job runs at a time.

When it finishes, the new folder is in the model library. **Use this** before you chat.

A small model learns what the dataset contains. Code-only data continues as code. Conversation data is required if you want greetings and short replies — quality will still be limited on a few-million-parameter network. For product-style chat, include an instruct model.

---

## Instances: domain experts made from a base

**Instances → New instance.** Pick a base, name the instance, and link a domain (or just describe it, for example “E-commerce”).

Creating an instance:

- copies the base’s weights into a new model, so the base stays exactly as it is;
- **locks** the base and records a fingerprint of its weights. **Bases → Check it is unchanged** compares against that fingerprint at any time;
- starts the instance at version 1.

**Specialize** trains the instance:

1. Tick the **domain datasets**.
2. Optionally pick a **replay dataset** and a share (for example 25%). That share of the training set comes from the replay data, which helps the instance keep what it already knew.
3. Choose steps, a learning rate (smaller values protect old skills), and resources.

Each finished run becomes a new **version** and shows two checks, both “lower is better”:

- **Domain fit** — how well the model predicts held-out domain data, before and after.
- **Old skills check** — the same for held-out replay data (or the data the base was trained on). A ratio near 1 means old skills survived; a large ratio means the instance forgot.

If you **stop** a run or it fails, the instance returns to exactly how it was. **Versions → Switch to this** rolls back to any earlier version and you can switch forward again.

Rules worth knowing:

- Only models trained here can be replicated. Hugging Face and Ollama models appear under Bases but cannot be replicated yet; they need an adapter backend that is not built.
- A base with instances cannot be unlocked or deleted until the instances are deleted.
- Instances are full copies, so each uses as much disk as its base. SmallGPT models are small, so this is cheap today.
- The quality checks measure next-token prediction, not agent reliability. Use **Domains** to measure tool use. A SmallGPT’s short context cannot hold agent prompts, so agentic domain training needs a larger base.

---

## Try

**Try** is a playground for any model or instance. Pick one at the top; every mode below uses that choice. Testing never changes the **active** model (the one Connect and `/v1` use). When you want a model to be the active one, press **Make this the active model**.

| Mode | What it does |
|---|---|
| **Chat** | A conversation with the picked model. A new model starts a new conversation. |
| **Complete** | Sends your text as-is, with no chat template. This is how a base model is meant to be used. Ctrl+Enter continues. |
| **Compare** | Sends one prompt to two models side by side, as raw continuation or as a chat turn. |
| **Practice tasks** | Runs a sandboxed agent job. The default plan is built in; choose "Let the model plan each step" to test the picked model as the agent. |
| **Domain check** | Runs a domain's practice tasks on the picked model, the same way the Domains page does. The result is saved as a run on that domain, so you can compare models on the same tasks. |

Small models trained here will produce poor text, and a plan from a model that was never trained to follow a tool format will fail. The results show that honestly; they are not a bug.

Try is a playground. Other products should call the gateway.

---

## Share the model with another app

**Connect**

1. Create a key (optional for local calls with no `Authorization` header).
2. Point the client at `http://127.0.0.1:8000/v1`.
3. Use `/v1/chat/completions` with the same shape as OpenAI.

If you send a Bearer token, it must match a key issued here.

---

## Resources

**Resources** shows CPU, RAM, and GPU, what is loaded, and whether a training job is running.

- **Use this** — make a loaded model the one in use (load new models from the Models page)
- **Release** / **Release everything** — free memory
- **Free cache** — drop unused GPU cache

---

## Honest limits

- One training job at a time.
- Dataset uploads are text-only today (max 80 MB). Vision and audio sectors are reserved, not implemented.
- Hugging Face / Ollama models are for inference here, not for in-hub fine-tuning.
- The built-in SmallGPT tokenizer is BPE-500 unless you train a new one when the default file is missing.
