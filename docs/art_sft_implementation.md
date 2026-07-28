# ART Serverless SFT — Implementation Trace

This document traces what happens mechanically when `01_sft_training.ipynb` calls `train_sft_from_file(...)` against ART's `ServerlessBackend`. It's the companion to [`art_sft_explainer.md`](./art_sft_explainer.md), which covers the *config surface* — here we walk the *code path* with file:line refs and short excerpts.

All file paths are relative to the installed ART package:

```
.venv/lib/python3.12/site-packages/art/
```

---

## 1. Entry point — `train_sft_from_file`

**File:** `art/utils/sft.py:342-452`

Public helper. Its job is to compute the per-batch learning-rate schedule, wrap it in a `TrainSFTConfig`, and hand off to `model.train_sft(...)`.

Row counting + total-batch math (`art/utils/sft.py:390-410`):

```python
row_count = get_file_row_count(file_path)              # sft.py:390
...
total_trajectories = row_count * epochs                # sft.py:401
total_batches = math.ceil(total_trajectories / batch_size)   # sft.py:409
warmup_steps = int(total_batches * warmup_ratio)       # sft.py:410
```

For our notebook's config (1000 rows × 3 epochs / `batch_size=4` → 750 total batches, 75 warmup steps).

Schedule computation, then the config construction (`art/utils/sft.py:415-445`):

```python
full_schedule = create_lr_schedule(
    total_steps=total_batches,
    peak_lr=peak_lr,
    method=schedule_type,
    warmup_steps=warmup_steps,
)                                                       # sft.py:416
learning_rates = full_schedule[initial_step:final_step] # sft.py:422
...
config = TrainSFTConfig(
    learning_rate=learning_rates,     # a Python LIST, one entry per batch
    batch_size=batch_size,
)                                                       # sft.py:442
```

**Note the shape**: `learning_rate` is a *list of floats* — the pydantic field accepts either `float | list[float]`. That's how warmup + decay get expressed to the trainer: there is no scheduler object, just a pre-baked list.

The final hand-off (`art/utils/sft.py:447`):

```python
await model.train_sft(trajectories, config, _config=_config, verbose=verbose)
```

The `trajectories` argument is a lazy `itertools.islice` over `iterate_file(...)` (`sft.py:432-440`) — no in-memory materialization.

---

## 2. LR schedule construction — `create_lr_schedule`

**File:** `art/utils/sft.py:80-142`

Not a HuggingFace `LRScheduler` — just a plain-Python list generator (`sft.py:117-140`):

```python
for step in range(total_steps):
    if step < warmup_steps:
        lr = min_lr + (peak_lr - min_lr) * ((step + 1) / warmup_steps)  # linear warmup
    else:
        progress = (step - warmup_steps) / (decay_steps - 1) if decay_steps > 1 else 0
        if method == "cosine":
            lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        elif method == "linear":
            lr = peak_lr - (peak_lr - min_lr) * progress
        elif method == "constant":
            lr = peak_lr
```

`min_lr` defaults to `0.0`, so `linear` decay ends at exactly zero. This runs client-side before any network I/O; the resulting list travels to the remote worker as a config field.

---

## 3. The config surface — `TrainSFTConfig`

**File:** `art/types.py:23-25`

The whole public SFT config is two fields:

```python
class TrainSFTConfig(pydantic.BaseModel):
    learning_rate: float | list[float] = 5e-5
    batch_size: int | Literal["auto"] = "auto"
```

Compare against `TrainConfig` (RL) at `art/types.py:17-20` which has `grad_accumulation_sequences` — the RL path exposes it, SFT does not. If it's not in this schema, it's decided remotely.

---

## 4. Dispatch — `TrainableModel.train_sft`

**File:** `art/model.py:1203-1247`

Thin dispatch to the registered backend. Adds one thing: it aggregates the per-batch metrics that the backend yields, then logs once at the end (`model.py:1240-1247`).

The actual delegation (`art/model.py:1229-1236`):

```python
async for metrics in self.backend()._train_sft(
    self,
    trajectories,
    config,
    _config,
    verbose,
):
    training_metrics.append(metrics)
```

`self.backend()` in our notebook is `ServerlessBackend`, so this jumps to `art/serverless/backend.py`.

---

## 5. The serverless implementation — `ServerlessBackend._train_sft`

**File:** `art/serverless/backend.py:368-552`

This is the load-bearing function. Four phases: serialize → upload → create job → poll.

### 5a. Serialize trajectories to a temp JSONL (`backend.py:413-427`)

```python
with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp_file:
    for trajectory in trajectories:
        line: dict[str, Any] = {
            "messages": trajectory.messages(),
        }
        if trajectory.tools:
            line["tools"] = trajectory.tools
        tmp_file.write(json.dumps(line) + "\n")
        num_trajectories += 1
    tmp_file_path = tmp_file.name
```

Streaming write — never loads the full trajectory list into memory. Note that `trajectory.messages()` is what serializes; tool schemas ride along if present.

### 5b. Upload as a W&B Artifact (`backend.py:444-477`)

```python
run = wandb.init(
    name=model.name,
    id=model.run_id or model.name,
    entity=model.entity,
    project=model.project,
    resume="allow",
    settings=wandb.Settings(api_key=self._client.api_key),
)                                                        # backend.py:446
...
artifact = wandb.Artifact(
    artifact_name,                                       # e.g. "reasoning-sft-...-sft-data-<uuid>"
    type="dataset",
    metadata={"format": "jsonl", "num_trajectories": num_trajectories},
)                                                        # backend.py:456
artifact.add_file(tmp_file_path, name="train.jsonl")
artifact = run.log_artifact(artifact)                    # backend.py:465
artifact = artifact.wait()                               # backend.py:467
...
run.finish()                                             # backend.py:477
```

The artifact URL then becomes the payload for the remote job (`backend.py:485-487`):

```python
training_data_url = (
    f"wandb-artifact:///{model.entity}/{model.project}/{artifact_name}:v0"
)
```

### 5c. Build the wire-config and create the job (`backend.py:494-509`)

```python
from .client import SFTTrainingConfig

sft_config: SFTTrainingConfig = {}
if config.batch_size != "auto":
    batch_size = resolve_sft_batch_size(
        batch_size=config.batch_size,
        default_batch_size=2,
    )
    sft_config["batch_size"] = batch_size
sft_config["learning_rate"] = config.learning_rate       # the LR list from step 1

sft_training_job = await self._client.sft_training_jobs.create(
    model_id=model.id,
    training_data_url=training_data_url,
    config=sft_config,
)                                                        # backend.py:505
```

Confirms what step 3 hinted at: exactly two fields make it across the wire — `batch_size` and `learning_rate`. Nothing else. LoRA rank, optimizer, precision, gradient accumulation — all decided server-side.

### 5d. Poll for events, yield metrics (`backend.py:511-552`)

The training itself is streamed back as an event log:

```python
while True:
    await asyncio.sleep(1)
    async for event in self._client.sft_training_jobs.events.list(
        training_job_id=sft_training_job.id, after=after or NOT_GIVEN
    ):                                                   # backend.py:517
        if event.type == "gradient_step":
            pbar.update(1)
            pbar.set_postfix(event.data)
            metrics = _canonicalize_upstream_metrics(
                {k: float(v) for k, v in event.data.items()}
            )
            yield {                                      # backend.py:527 — this yields back to step 4
                **metrics,
                "data/step_num_trajectories": float(num_trajectories),
                TRAIN_GRADIENT_STEPS_KEY: float(num_batches),
            }
        elif event.type == "training_started":
            num_batches = event.data.get("num_sequences", 0)   # backend.py:533
            if pbar is None:
                pbar = tqdm.tqdm(total=num_batches, desc="train sft")
        elif event.type == "training_ended":
            ...
            return                                       # backend.py:544
        elif event.type == "training_failed":
            error_message = event.data.get("error_message", "SFT training failed with an unknown error")
            raise RuntimeError(f"SFT training job failed: {error_message}")  # backend.py:551
```

Four event types: `training_started` (arrives with `num_sequences` — this is what the tqdm bar tops out at), `gradient_step` (once per batch, carries the loss/metrics dict), `training_ended` (clean exit), `training_failed` (raises).

---

## 6. The client SDK — `art.serverless.client`

**File:** `art/serverless/client.py`

### 6a. Wire schema (`client.py:69-71`)

```python
class SFTTrainingConfig(TypedDict, total=False):
    batch_size: int | None
    learning_rate: float | list[float] | None
```

Same two fields, confirmed at the SDK layer.

### 6b. The HTTP POST (`client.py:233-249`)

```python
class SFTTrainingJobs(AsyncAPIResource):
    async def create(
        self,
        *,
        model_id: str,
        training_data_url: str,
        config: SFTTrainingConfig | None = None,
    ) -> SFTTrainingJob:
        return await self._post(
            "/preview/sft-training-jobs",
            cast_to=SFTTrainingJob,
            body={
                "model_id": model_id,
                "training_data_url": training_data_url,
                "config": config,
            },
        )                                                # client.py:241
```

The base URL comes from `Client.__init__` at `client.py:271`: `https://api.training.wandb.ai/v1`. So the effective endpoint is `POST https://api.training.wandb.ai/v1/preview/sft-training-jobs`.

### 6c. Event enum (`client.py:87-92`)

```python
class TrainingJobEvent(BaseModel):
    id: str
    type: Literal[
        "training_started", "gradient_step", "training_ended", "training_failed"
    ]
    data: dict[str, Any]
```

The `data` field is a free-form dict — that's why `backend.py:524` does `{k: float(v) for k, v in event.data.items()}` before yielding; it trusts the upstream to send numeric metrics.

---

## 7. Beyond the API boundary: the local reference implementation

The serverless client stops at `POST /preview/sft-training-jobs`. The actual training loop, checkpoint save, and W&B artifact publication all run on OpenPipe's remote workers — but those workers use this same ART library. So the on-disk source of truth for *what runs remotely* is still in `.venv/lib/python3.12/site-packages/art/`, just under the `LocalBackend` + Unsloth paths rather than the serverless one.

The remote runs the same code with its own defaults; the only difference is that a serverless client can't override the internals from `TrainSFTConfig` (which only exposes `learning_rate` and `batch_size`).

### 7a. LocalBackend dispatch — `local/backend.py:971-1096`

`LocalBackend._train_sft` tokenizes trajectories into `SFTBatch` objects and hands them to the model's `UnslothService`:

```python
async for result in service.train_sft(batches, service_config, verbose):   # local/backend.py:1070
    ...
    yield {**result, ...}                                                  # local/backend.py:1079
```

### 7b. Service orchestration — `unsloth/service.py:809-868`

`UnslothService.train_sft` is the layer that both drives the training loop *and* saves the checkpoint at the end:

```python
async for result in run_unsloth_sft_training(                              # unsloth/service.py:838
    self._state,
    batches,
    verbose=verbose,
    max_grad_norm=1.0,
):
    yield {
        "loss/train": result["loss"],
        "loss/learning_rate": result["learning_rate"],
        "loss/grad_norm": result["grad_norm"],
    }

checkpoint_dir = save_checkpoint(                                          # unsloth/service.py:850
    trainer=self._state.trainer,
    output_dir=self.output_dir,
    verbose=verbose,
)
```

Notice `save_checkpoint(...)` is **outside** the `async for` — one save at the end of the whole SFT call, not per-batch.

### 7c. The training loop — `unsloth/train.py:873-949`

`run_unsloth_sft_training` is the actual optimizer loop. It writes nothing to disk; it just yields metrics per batch.

```python
for batch_idx, batch in enumerate(batches):
    for param_group in optimizer.param_groups:
        param_group["lr"] = batch.learning_rate                            # unsloth/train.py:897

    for trajectory_tensor in batch.trajectory_tensors:
        outputs = ctx.peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,                                                 # unsloth/train.py:914
            num_items_in_batch=num_trainable_tokens,
        )
        loss = outputs.loss
        loss.backward()                                                    # unsloth/train.py:918
        batch_loss += loss.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        ctx.peft_model.parameters(),
        max_grad_norm,                                                     # unsloth/train.py:921
    ).item()
    optimizer.step()                                                       # unsloth/train.py:926
    optimizer.zero_grad()
    ...
    yield {"loss": batch_loss, "learning_rate": ..., "grad_norm": ..., ...}
```

Key observations:
- **Per-batch LR** is set by pulling from the list we baked in step 1 (`unsloth/train.py:897`).
- **No explicit loss function**: `outputs.loss` is whatever the PEFT-wrapped causal-LM head returns given `labels`. Standard HuggingFace cross-entropy over tokens where `label != -100`. Completion-only masking (system+user tokens set to `-100`) happens upstream during tokenization, via Unsloth's `train_on_responses_only_fn`.
- **Grad clipping** at `max_grad_norm=1.0`, hardcoded (`unsloth/train.py:879` default).

### 7d. Checkpoint save — `unsloth/service.py:58-100`

`save_checkpoint` writes the LoRA adapter to disk:

```python
def save_checkpoint(trainer: "GRPOTrainer", output_dir: str, verbose: bool = False) -> str:
    ...
    next_step = get_step_from_dir(output_dir) + 1                          # unsloth/service.py:93
    checkpoint_dir = get_step_checkpoint_dir(output_dir, next_step)        # unsloth/service.py:94
    os.makedirs(checkpoint_dir, exist_ok=True)
    trainer.save_model(checkpoint_dir)                                     # unsloth/service.py:96
    convert_checkpoint_if_needed(checkpoint_dir)
    ...
    return checkpoint_dir
```

`trainer.save_model(...)` is TRL's method — it writes `adapter_config.json`, `adapter_model.safetensors`, and tokenizer files to `{output_dir}/{next_step:04d}/`. The "step" here is **per-SFT-call, not per-batch**: first run → `0001/`, resume for another run → `0002/`.

Concrete path on disk:

```
{art_path}/{project}/models/{model_name}/checkpoints/
    0001/
        adapter_config.json
        adapter_model.safetensors
        tokenizer.json
        ...
```

If you want intermediate checkpoints during a long SFT run, you'd have to break it into multiple `train_sft_from_file` calls using `initial_step` / `final_step` to slice the LR schedule. There's no per-N-batches checkpointing knob.

### 7e. W&B artifact publication — `utils/deployment/wandb.py:36-108`

`deploy_wandb` uploads the on-disk checkpoint as a W&B artifact:

```python
artifact = wandb.Artifact(
    model.name,
    type="lora",                                                           # wandb.py:85
    metadata=metadata,
    storage_region="coreweave-us",
)
artifact.add_dir(checkpoint_path)                                          # wandb.py:89
artifact = run.log_artifact(artifact, aliases=[f"step{step}", "latest"])   # wandb.py:90
```

This produces a W&B artifact at `{entity}/{project}/{model.name}:step{N}` with alias `latest` — exactly the naming that `_experimental_pull_model_checkpoint` (`serverless/backend.py:598-618`) expects when it goes to read a checkpoint back.

**Nothing inside `_train_sft` (local or serverless) invokes `deploy_wandb` automatically.** In the serverless case, the remote OpenPipe worker calls it (or an equivalent) after `save_checkpoint` completes, publishing under **your** W&B entity/project because the auth key is derived from `model.id`. That's why the artifact just appears in your account without any client-side upload.

### 7f. Provenance stamp — `serverless/backend.py:540-543`

Back on the client, once `training_ended` arrives:

```python
elif event.type == "training_ended":
    if pbar is not None:
        pbar.close()
    wandb_run = model._get_wandb_run()
    if wandb_run is not None:
        record_provenance(wandb_run, "serverless-sft")                     # backend.py:543
```

`record_provenance` (`art/utils/record_provenance.py`) just stamps metadata onto our W&B run's config so W&B UI knows this run produced a `serverless-sft` LoRA. The artifact itself was already published server-side by this point.

---

## 8. Data flow, end to end

| Step | Where it runs | What gets written to W&B |
|---|---|---|
| Serialize + upload training data | Client (`backend.py:456-465`) | Dataset artifact `{model.name}-sft-data-<uuid>` |
| POST `/preview/sft-training-jobs` | Client → OpenPipe API (`backend.py:505`) | Nothing (creates a job record on OpenPipe) |
| Training loop | **Remote worker**, mirrors `unsloth/train.py:873` | Streams metrics via SSE `gradient_step` events |
| Save adapter to disk | **Remote worker**, mirrors `unsloth/service.py:850` | Nothing (writes to remote local disk) |
| Publish LoRA as W&B artifact | **Remote worker**, mirrors `utils/deployment/wandb.py:90` | LoRA artifact `{model.name}:step{N}`, alias `latest` |
| Fire `training_ended` event | Remote worker | — |
| Provenance stamp | Client (`backend.py:543`) | Tags the W&B run's config with `serverless-sft` |
| *(Later)* Pull checkpoint | Client (`backend.py:598-636`) | Reads the LoRA artifact back down |
| *(Later)* Serve inference | W&B Inference resolves `wandb-artifact:///...` | Loads the LoRA into vLLM |

---

## 9. Training metrics logging cadence

Section 4 noted in passing that `TrainableModel.train_sft` "aggregates the per-batch metrics that the backend yields, then logs once at the end." That single line has larger consequences than it looks — it means an entire SFT run produces exactly **one** W&B log point for training metrics, not a per-batch loss curve. This section spells that out.

### 9a. Backend yields per-batch metrics but doesn't log them

`ServerlessBackend._train_sft` (`serverless/backend.py:520-531`) receives `gradient_step` events from the remote worker and yields a metrics dict per batch:

```python
if event.type == "gradient_step":
    pbar.update(1)
    pbar.set_postfix(event.data)                # only place per-step data surfaces
    metrics = _canonicalize_upstream_metrics(
        {k: float(v) for k, v in event.data.items()}
    )
    yield {
        **metrics,
        "data/step_num_trajectories": float(num_trajectories),
        TRAIN_GRADIENT_STEPS_KEY: float(num_batches),
    }                                            # backend.py:527
```

`pbar.set_postfix(event.data)` is the only per-step surface — that's where the "step 42/1875, loss=1.23" text on the tqdm bar comes from. There is no `run.log(...)` call inside the poll loop.

### 9b. Client collects the whole run into a list, averages at the end

`TrainableModel.train_sft` (`model.py:1223-1247`):

```python
# Train (backend yields metrics for each batch without logging)
# Collect all metrics and aggregate them at the end (same as RL)
training_metrics: list[dict[str, float]] = []
trainer_started = time.monotonic()
async for metrics in self.backend()._train_sft(...):
    training_metrics.append(metrics)                     # append only, no log
trainer_elapsed = time.monotonic() - trainer_started

if training_metrics:
    avg_metrics = average_metric_samples(training_metrics)   # ONE aggregation
    avg_metrics["time/step_trainer_s"] = trainer_elapsed
    step = await self.get_step()
    await self.log(                                         # ONE log call
        trajectories=None, split="train", metrics=avg_metrics, step=step
    )
```

The inline comment on line 1224 (`# Train (backend yields metrics for each batch without logging)`) is the authoritative statement of intent. Per-batch values exist in `training_metrics[i]` but nothing ever emits them to W&B individually.

### 9c. The single log sink

`self.log(...)` → `_log_metrics(...)` (`model.py:631-683`) → `run.log(prefixed)`. That's the only training-metrics `run.log` call in the entire ART package (verifiable with `grep -rn "run.log" art/`; the only other matches are `run.log_artifact` for dataset JSONL and checkpoint uploads). So per SFT call: one wandb history row, containing `train/loss`, `train/learning_rate`, `train/grad_norm`, `time/step_trainer_s`, etc. — each averaged across all batches of the run.

### 9d. Related bug: metrics may land in the wrong W&B entity

`_get_wandb_run` (`model.py:587-603`) does not pass `entity=self.entity` when it lazily creates the run that receives that single log call. If the user's default W&B entity differs from `model.entity`, the metrics point ends up in a different entity's copy of the project — while the artifact-upload run (which *does* pass `entity=model.entity`, `backend.py:450`) correctly writes to `model.entity`. Users see "no metrics" on the run page they expect. See [`bug_fixes.md`](./bug_fixes.md) for the full trace and workaround (`os.environ["WANDB_ENTITY"] = WANDB_ENTITY`, applied in `01_sft_training.ipynb` cell `c9903d13`).

### 9e. Workaround for a real loss curve: segment the call

`train_sft_from_file` accepts `initial_step` and `final_step` kwargs (`utils/sft.py:342-452`). Splitting one long run into N segments produces N aggregated log points instead of 1 — because each call goes through the "yield → collect → aggregate → log once" cycle independently:

```python
import math

segments = 10
total_batches = math.ceil(row_count * epochs / batch_size)
step_size = total_batches // segments
for i in range(segments):
    await train_sft_from_file(
        model=model,
        file_path=str(train_path),
        epochs=epochs, batch_size=batch_size,
        peak_lr=peak_lr, schedule_type="linear", warmup_ratio=0.1,
        initial_step=i * step_size,
        final_step=(i + 1) * step_size if i < segments - 1 else None,
        verbose=True,
    )
```

The LR schedule inside `train_sft_from_file` is still computed *globally* (`sft.py:416`, `total_steps=total_batches`) and then sliced (`sft.py:422`, `full_schedule[initial_step:final_step]`), so warmup and decay behave the same as a single run.

### 9f. Is segmented training mathematically equivalent to one long call?

Close, but not strictly.

| Property | Preserved across segments? | Why |
|---|---|---|
| LR schedule (warmup + decay) | Yes | Schedule computed globally on `total_batches`, then sliced (`sft.py:416, 422`) |
| Data ordering / shuffle | Yes | `iterate_file` (`sft.py:275`) uses `random.Random(seed + epoch)`, which is deterministic; skipping via `initial_skip` advances rng state identically to a single run |
| Model weights across segments | Yes (assumed) | Same `model.id`; the training service is expected to resume from the latest checkpoint |
| **Optimizer state (Adam momentum / variance)** | **Unknown — likely no** | Standard LoRA checkpoints save adapter weights only, not optimizer state. If the training service re-inits the optimizer between calls, segment 2 starts with fresh `m=0, v=0` — Adam's second-moment estimate has to "re-warm" |
| Batch-level loss curve in W&B | No | You get N segment averages, not per-batch |
| Wall-clock time | No | N × job-startup overhead added |
| Bookkeeping (W&B artifacts) | No | N `-sft-data-<uuid>` dataset artifacts uploaded (`backend.py:456`), one per segment |

Practical rule of thumb: 5-10 segments is safe for observability (any Adam-reset transient is small relative to per-segment step counts). 100+ segments stacks the resets and you're no longer approximating a single run. To verify empirically, run the same config at N=1 and N=5 with fixed seed — if final eval accuracy is within noise, you're fine.

---

## Call graph

**Serverless (this notebook):**

`train_sft_from_file` (`utils/sft.py:342`) → `create_lr_schedule` (`utils/sft.py:80`) + `TrainSFTConfig` (`types.py:23`) → `TrainableModel.train_sft` (`model.py:1203`) → `ServerlessBackend._train_sft` (`serverless/backend.py:368`) → serialize JSONL + `wandb.log_artifact` (`backend.py:465`) → `SFTTrainingJobs.create` `POST /preview/sft-training-jobs` (`serverless/client.py:234`) → poll `sft_training_jobs.events.list` (`backend.py:517`) → `record_provenance` on `training_ended` (`backend.py:543`).

**Remote worker (out of process, but same library):**

`LocalBackend._train_sft` (`local/backend.py:971`) → `UnslothService.train_sft` (`unsloth/service.py:809`) → `run_unsloth_sft_training` loop (`unsloth/train.py:873`) → `save_checkpoint` once at end (`unsloth/service.py:58`) → `deploy_wandb` (`utils/deployment/wandb.py:36`) publishes LoRA artifact.
