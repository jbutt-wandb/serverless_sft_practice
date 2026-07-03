# ART's SFT Surface — A Tutorial-Sized Explainer

This document explains how supervised fine-tuning (SFT) is implemented in [OpenPipe's ART library](https://github.com/OpenPipe/ART), focused on the slice that `01_sft_training.ipynb` actually uses: `train_sft_from_file` against the serverless backend. Every claim cites a `file:line` ref into the installed library at `.venv/lib/python3.12/site-packages/art/` so you can verify it yourself.

## 30-second summary

ART's serverless SFT path is, mechanically, a thin wrapper around:

1. Serialize your in-memory trajectories to a JSONL file (one `{"messages": [...]}` per line).
2. Upload that JSONL as a W&B artifact.
3. Call a remote `sft_training_jobs.create(...)` endpoint with a two-field config: `batch_size` and `learning_rate` (where `learning_rate` is a precomputed per-batch list — that's how ART implements warmup + decay).
4. Stream training events back over the W&B/OpenPipe channel and update a progress bar.

The only entry point you'll touch in the tutorial is `train_sft_from_file` from `art.utils.sft`. Everything else is internal.

## The call shape

This is the call our training notebook makes (`01_sft_training.ipynb`):

```python
from art.utils.sft import train_sft_from_file

await train_sft_from_file(
    model=model,
    file_path=str(train_path),
    epochs=3,
    batch_size=4,
    peak_lr=2e-4,
    schedule_type="linear",
    warmup_ratio=0.1,
    verbose=True,
)
```

Function signature lives at `art/utils/sft.py:342`. Everything below is a per-parameter walkthrough.

## Parameter reference

### `model`

**What it does**: The `TrainableModel` instance you want to fine-tune. Must already be registered with a backend (in our case, `ServerlessBackend.register(model)`).

**Default**: required.

**Tutorial value**: our `model = art.TrainableModel(name=..., project=..., base_model="OpenPipe/Qwen3-14B-Instruct")`.

**Notes**: The model's `base_model` and any `_internal_config` were fixed at construction time. `train_sft_from_file` does not let you change LoRA rank, target_modules, optimizer, etc. — those live on the model object (and for the serverless backend, most of them are decided server-side anyway; see "What's not exposed" below).

---

### `file_path`

**What it does**: Path to a JSONL file. Each line is a JSON object with a `messages` array (OpenAI chat format) and optional `tools`. ART parses each line via `_parse_jsonl_line` (`art/utils/sft.py:34`).

**Default**: required.

**Tutorial value**: `train_path = .art/train.jsonl` (written from our combined reasoning + chat trajectories).

**Notes**: The `.jsonl` extension is enforced by `get_file_row_count` (`art/utils/sft.py:69`) — it raises if the suffix is wrong. The file is streamed (not loaded into memory) by `iterate_file` (`art/utils/sft.py:275`), which makes 10 GB+ files practical.

---

### `epochs`

**What it does**: Number of complete passes over `file_path`. Each epoch reshuffles with `seed + epoch_number` so the order changes across passes.

**Default**: `1` (`art/utils/sft.py:345`).

**Tutorial value**: `3`.

**Notes**: Total batches = `ceil(row_count * epochs / batch_size)` (`art/utils/sft.py:409`). The LR schedule (warmup + decay) is computed once across *all* epochs combined, not per-epoch. So bumping `epochs` extends the decay tail rather than restarting warmup. For our 1000-row subset, 3 epochs gives the LoRA adapter enough exposure to saturate without overfitting; for >10k-row datasets, 1 epoch is usually plenty.

---

### `batch_size`

**What it does**: Number of trajectories per training step. This is the **effective** batch — ART's public SFT surface does not expose gradient accumulation, so what you set is what hits the optimizer (see "What's not exposed").

**Default**: `2` (`art/utils/sft.py:346`).

**Tutorial value**: `4`.

**Notes**: The TrainSFTConfig schema (`art/types.py:23`) has only two fields total — `learning_rate` and `batch_size` — and the serverless client schema (`art/serverless/client.py:69`) mirrors that exactly. So if the remote service is doing micro-batching + accumulation underneath, it's invisible from here. For Qwen3-14B on a single H100, 4 is a reasonable ceiling at typical reasoning-trace lengths; pushing higher risks OOM on the remote worker. Pushing lower (1 or 2) is the lever to pull if you hit memory issues, at the cost of noisier gradients.

---

### `peak_lr`

**What it does**: Peak learning rate, reached at the end of warmup and held or decayed from there. Fed into `create_lr_schedule` (`art/utils/sft.py:80`) which generates the per-step LR list.

**Default**: `2e-4` (`art/utils/sft.py:347`).

**Tutorial value**: `2e-4`.

**Notes**: This is in standard LoRA-SFT territory — Unsloth's reference notebooks use the same magnitude. For full-parameter fine-tuning you'd drop two orders of magnitude (~2e-6 to 5e-6). Cutting `peak_lr` is the first thing to try if loss spikes or the adapter overshoots; raising it past ~5e-4 with rank-8 LoRA tends to destabilize training.

---

### `schedule_type`

**What it does**: How the LR decays after warmup. Three options, implemented in `create_lr_schedule` (`art/utils/sft.py:117-138`):

- `"linear"` — linear decay from `peak_lr` to `min_lr` (which defaults to `0.0`).
- `"cosine"` — cosine annealing: smooth half-cosine from `peak_lr` to `min_lr`.
- `"constant"` — flat at `peak_lr` after warmup (no decay).

**Default**: `"linear"` (`art/utils/sft.py:348`).

**Tutorial value**: `"linear"`.

**Notes**: For short SFT runs (a few hundred steps), `"linear"` and `"cosine"` give nearly indistinguishable results. `"constant"` is fine if you're micro-tuning and want the LR pinned. The decay reaches zero by the final step on both `linear` and `cosine`, so there's no need to set a `final_lr`.

---

### `warmup_ratio`

**What it does**: Fraction of total batches used for linear warmup from 0 to `peak_lr`. Converted to a step count at `art/utils/sft.py:410`: `warmup_steps = int(total_batches * warmup_ratio)`.

**Default**: `0.1` (`art/utils/sft.py:349`).

**Tutorial value**: `0.1`.

**Notes**: With our 1000-row dataset at `batch_size=4, epochs=3` → 750 total batches → 75 warmup steps. Warmup is most important for the first epoch — once the LoRA adapter has any signal, the schedule's safe to ramp. If you're running fewer than ~30 total steps, set `warmup_ratio=0.0` and just use `schedule_type="constant"` instead.

---

### `initial_step` and `final_step`

**What they do**: Train only the slice `learning_rates[initial_step:final_step]` (`art/utils/sft.py:422`). Trajectories before `initial_step` are skipped on the file iterator (`skip_trajectories = initial_step * batch_size`, line 402).

**Defaults**: `initial_step=0`, `final_step=None` (train to end).

**Tutorial value**: not set.

**Notes**: The use case is segmented training — train for N steps, run an eval/benchmark, then resume from `initial_step=N` for the next segment. The LR schedule is still computed across the full dataset, so resuming at step N gets the correct decayed LR, not a fresh warmup. For our tutorial we just run the whole thing in one shot.

---

### `verbose`

**What it does**: Toggles a handful of `print()` statements: row count, batch count, schedule choice, peak LR, and serverless-upload progress (`art/utils/sft.py:392-428` and `art/serverless/backend.py` throughout `_train_sft`).

**Default**: `False`.

**Tutorial value**: `True`.

**Notes**: Worth keeping `True` for tutorial-scale runs. The tqdm progress bar shows up regardless; this just adds the upfront banner.

---

### `shuffle_buffer_size`

**What it does**: Size of the in-memory shuffle buffer used by `iterate_file` (`art/utils/sft.py:275`). Trajectories accumulate into a buffer of this size, then are randomly popped — buffer-based shuffling that doesn't require loading the full dataset.

**Default**: `10000` (`art/utils/sft.py:354`).

**Tutorial value**: not set (uses default).

**Notes**: For our 1000-row subset, the buffer is larger than the dataset, so it degenerates to a full in-memory shuffle (which is what you want for small data anyway). Reduce this only if you're training from a multi-GB JSONL on a memory-constrained machine.

---

### `_config`

**What it does**: An "experimental" escape hatch for backend-specific knobs (`art/utils/sft.py:374`).

**Default**: `None`.

**Tutorial value**: not set.

**Notes**: Currently a placeholder — `dev.TrainSFTConfig` at `art/dev/train.py:41` is literally an empty `TypedDict` with no fields. Compare to the RL-side `dev.TrainConfig` right above it (~20 experimental fields). So as of this library version, passing `_config={...}` does nothing for SFT. Worth checking on future versions of ART if you outgrow the public surface.

## Under the hood (the path from `train_sft_from_file` to the remote)

For readers who want to trace what actually happens when you `await`:

1. **`train_sft_from_file` precomputes the schedule** (`art/utils/sft.py:416-422`). It calls `create_lr_schedule(total_steps=total_batches, peak_lr, method=schedule_type, warmup_steps)` and ends up with a Python list of length `total_batches`. That list — *not* a scheduler object — is what flows into the trainer.

2. **It builds a `TrainSFTConfig`** (`art/utils/sft.py:442-445`) with `learning_rate=<the list>` and `batch_size=<int>`. The pydantic schema (`art/types.py:23`) accepts `learning_rate` as either a scalar or a list, exactly for this case.

3. **It calls `model.train_sft(trajectories, config, _config=_config, verbose=verbose)`** (`art/utils/sft.py:447-452`). The trajectories here are a lazy `itertools.islice` over `iterate_file` — no full materialization in memory.

4. **`TrainableModel.train_sft`** (`art/model.py:1203`) dispatches to whichever backend the model is registered with. For our notebook that's `ServerlessBackend._train_sft` (`art/serverless/backend.py:368`).

5. **The serverless backend serializes** (`art/serverless/backend.py:415-426`): it iterates the trajectories generator, writes each as a JSON line to a `NamedTemporaryFile`, and uploads the resulting `.jsonl` as a versioned W&B artifact (`run.log_artifact(...)`).

6. **It calls the remote API** (`art/serverless/backend.py:505-509`):
   ```python
   sft_training_job = await self._client.sft_training_jobs.create(
       model_id=model.id,
       training_data_url=training_data_url,  # wandb-artifact:/// URL
       config=sft_config,                    # {"batch_size": int, "learning_rate": [list]}
   )
   ```
   The `SFTTrainingConfig` schema (`art/serverless/client.py:69`) has only two fields — `batch_size` and `learning_rate`. No LoRA, no optimizer, no precision flag. Everything else is decided remotely.

7. **It polls for events** (`art/serverless/backend.py:516+`): streams `gradient_step` and other events from `sft_training_jobs.events.list(...)` and updates the tqdm bar.

If you switch to `LocalBackend` instead, the picture changes substantially: ART trains in-process via Unsloth's `GRPOTrainer` (yes, that's the trainer class — it handles SFT too), and the full `InternalModelConfig` / `PeftArgs` / `TrainerArgs` surface in `art/dev/model.py` becomes available. That's where you'd find rank, alpha, target_modules, optim choice, `gradient_accumulation_steps`, gradient checkpointing, and so on. None of that is reachable through the serverless surface.

## What's *not* exposed (so you don't waste time looking)

The serverless SFT API surface is intentionally minimal. Knobs that have no slot in the public path:

| Knob | Where it lives instead |
|---|---|
| Gradient accumulation | Not exposed for SFT anywhere. Exists for RL (`art/types.py:20` — `TrainConfig.grad_accumulation_sequences`), and as `TrainerArgs.gradient_accumulation_steps` in the local Unsloth path, but the serverless SFT API doesn't accept it. |
| LoRA rank / alpha / target_modules / dropout | Decided remotely. Locally these live in `PeftArgs` (`art/dev/model.py:206`). |
| Optimizer choice (AdamW 8-bit, Lion, etc.) | Decided remotely. Local default is `paged_adamw_8bit` set in `art/dev/get_model_config.py`. |
| Weight decay / max grad norm | Decided remotely. Local lives in `TrainerArgs`. |
| bf16 / fp16 precision | Decided remotely. |
| Gradient checkpointing | Decided remotely. (Local default is on, via Unsloth.) |
| `max_seq_length` | Decided remotely (and capped by what the base model supports). |
| Custom loss / completion-only masking | Decided remotely. (Local applies completion-only masking via Unsloth's `train_on_responses_only_fn`.) |

If any of these become a blocker, the path is: (a) file an issue against ART for the knob to be added to `SFTTrainingConfig`, or (b) switch to `LocalBackend` and configure it via `InternalModelConfig` on the `TrainableModel`.

## Tutorial values at a glance

The values our notebook uses, and a one-line rationale for each:

| Param | Value | Why |
|---|---|---|
| `epochs` | `3` | 1000-row subset; LoRA needs a few passes to saturate at this scale. |
| `batch_size` | `4` | Effective batch (no accumulation available). Pragmatic ceiling for Qwen3-14B at our seq lengths. |
| `peak_lr` | `2e-4` | Standard LoRA SFT magnitude; matches Unsloth's reference notebook for the same base model. |
| `schedule_type` | `"linear"` | Simple decay; cosine would be ~equivalent at our step count. |
| `warmup_ratio` | `0.1` | ~75 warmup steps over ~750 total batches — enough to stabilize the first epoch. |
| `verbose` | `True` | Useful narration for a tutorial run; turn off for production. |

## Quick reference (function signature, defaults)

```
async def train_sft_from_file(
    model: TrainableModel,
    file_path: str,
    epochs: int = 1,
    batch_size: int = 2,
    peak_lr: float = 2e-4,
    schedule_type: Literal["cosine", "linear", "constant"] = "linear",
    warmup_ratio: float = 0.1,
    initial_step: int = 0,
    final_step: int | None = None,
    _config: DevTrainSFTConfig | None = None,
    verbose: bool = False,
    shuffle_buffer_size: int = 10000,
) -> None
```

Source: `art/utils/sft.py:342`. Public re-export: `from art.utils.sft import train_sft_from_file`.
