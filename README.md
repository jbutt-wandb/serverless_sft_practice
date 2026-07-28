# Serverless SFT tutorials — ART on W&B

Two paired-notebook tutorials that fine-tune large open-weight LLMs via [OpenPipe ART's serverless backend](https://art.openpipe.ai/fundamentals/sft-training). Training runs on W&B-managed GPUs; the LoRA adapter is saved as a W&B Artifact.

| Tutorial | Base model | Trained behavior | Inference path |
|---|---|---|---|
| [`notebooks/math_reasoning/`](notebooks/math_reasoning/) | `Qwen/Qwen3.6-27B` (native thinking mode) | Improved math-reasoning accuracy on held-out problems | W&B Inference (`api.inference.wandb.ai/v1`) — no local GPU |
| [`notebooks/multilingual/`](notebooks/multilingual/) | `OpenPipe/Qwen3-14B-Instruct` | Reasoning traces in target language (en/fr/es/it/de) | Local MPS via `transformers` + `PEFT` — Apple Silicon |

## Math-reasoning tutorial

Ported from [Unsloth's Qwen3-14B notebook](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_%2814B%29-Reasoning-Conversational.ipynb). Data recipe: 75% math reasoning (`unsloth/OpenMathReasoning-mini`) + 25% general chat (`mlabonne/FineTome-100k`), matching Unsloth's published mix.

| Notebook | What it does |
|---|---|
| `notebooks/math_reasoning/01_sft_training.ipynb` | Loads `unsloth/OpenMathReasoning-mini` (cot) + `mlabonne/FineTome-100k`, subsets to `N_REASON=1125 + N_CHAT=375` for training and `N_EVAL=25` held-out reasoning problems. Reshapes into ART's `{"messages": [...]}` JSONL and runs SFT via `art.serverless.backend.ServerlessBackend`. Hands off `last_artifact.txt` and `last_eval_path.txt` to the inference notebook. |
| `notebooks/math_reasoning/02_inference.ipynb` | Loads the trained adapter through W&B Inference, compares tuned vs base on one qualitative math problem, then runs a 25-problem accuracy eval. Base and tuned answers are graded in parallel by `moonshotai/Kimi-K2.6` as an LLM judge. Reports base %, tuned %, delta pp, and renders one disagreement side-by-side. |

Key training config (see `01_sft_training.ipynb`): `epochs=5`, `batch_size=4`, `peak_lr=2e-4`, cosine schedule with `warmup_ratio=0.1`.

## Multilingual reasoning tutorial

Ported from [Hugging Face TRL's `sft_trl_lora_qlora.ipynb`](https://github.com/huggingface/trl/blob/main/examples/notebooks/sft_trl_lora_qlora.ipynb). Data recipe: `HuggingFaceH4/Multilingual-Thinking` (1,000 rows, 5 languages) subset to 120 samples — matches TRL's demo scale exactly (30 batches × effective batch size 4).

| Notebook | What it does |
|---|---|
| `notebooks/multilingual/01_sft_training.ipynb` | Loads `HuggingFaceH4/Multilingual-Thinking`, applies TRL's `merge_thinking_and_remove_key` preprocessing to fold the `thinking` field into inline `<think>...</think>` tags, subsets to 120 rows, and runs SFT via ART's serverless backend. Base model `OpenPipe/Qwen3-14B-Instruct` (same family + size as TRL's base). |
| `notebooks/multilingual/02_inference.ipynb` | Pulls the LoRA adapter to local disk via ART's `_experimental_pull_model_checkpoint`, loads base Qwen3-14B in bfloat16 on Apple **MPS** (~28GB unified memory) via `transformers` + `PEFT`, attaches the adapter, then generates against 5 prompts (one per language) in two phases — all base responses first, then all tuned — caching each to `eval_results/generations_{MODEL_NAME}.json` and skipping generation entirely when the cache is already complete (`OVERRIDE_CACHE` forces a refresh). A **deterministic** `lingua` verifier (no LLM judge) scores each `<think>` block 0–2: +1 for non-empty reasoning text, +1 if it's in the requested language. Reports the base vs tuned score delta. |

Key training config: `epochs=1`, `batch_size=4`, `peak_lr=2e-4`, linear schedule with `warmup_ratio≈0.167` (5 warmup steps of 30 total) — matches TRL exactly.

**Delta from TRL that ART can't cover:** TRL sets `LoraConfig(r=32, α=32, all attn+MLP targets)`. ART's `TrainSFTConfig` only exposes `batch_size` + `learning_rate` — LoRA rank/alpha are decided by the ART worker.

**Why not Unsloth for local inference?** Unsloth's Triton kernels are CUDA-only. `bitsandbytes` 4-bit quantization is also CUDA-only. Apple MPS uses bfloat16 directly — no quantization needed at 14B (~28GB in unified memory).

## Docs

Supplementary explainers under `docs/`:

- [`docs/art_sft_explainer.md`](docs/art_sft_explainer.md) — user-facing config surface: every `train_sft_from_file` parameter, what it does, suggested values.
- [`docs/art_sft_implementation.md`](docs/art_sft_implementation.md) — code-path trace with file:line refs into the installed ART library, including §9 on training-metrics logging cadence (single-aggregated-log-per-call behavior + segment-splitting workaround).
- [`docs/bug_fixes.md`](docs/bug_fixes.md) — ART library bugs encountered here, structured for filing as GitHub issues. Currently: `_get_wandb_run` entity-drop bug with proposed patch.
- [`docs/notebook_survey.md`](docs/notebook_survey.md) — Full inventory of Unsloth (~110) + TRL (12) notebooks scored for ART adaptability. Shortlist top pick: TRL `grpo_agent.ipynb`; #2 pick: this multilingual example (already ported).

## Prereqs

- Python 3.11 or 3.12
- [`uv`](https://docs.astral.sh/uv/)
- A W&B account with access to the `wandb-smle` entity
- Apple Silicon Mac (for the multilingual inference notebook — MPS)
- `.env` populated from `.env.example`:
  - `WANDB_API_KEY` — required. Auths ART's serverless training call, the W&B Inference calls (math tutorial), and the Kimi judge (math tutorial). The multilingual tutorial's verifier is fully local (no network).
  - `HUGGINGFACEHUB_API_TOKEN` — optional; all datasets and the base models are public.

## Run

```bash
uv sync
uv run jupyter lab
```

Pick a tutorial subfolder, open `01_sft_training.ipynb` first, wait for the SFT run to finish (writes `last_artifact.txt`), then open `02_inference.ipynb`.

Wall-clock rough guide:

**Math tutorial**
- Training: 20-60 min (1500 trajectories × 5 epochs on Qwen3.6-27B via ART serverless).
- 25-problem LLM-as-judge accuracy eval: ~15-40 min.

**Multilingual tutorial**
- Training: ~5-10 min (120 samples × 1 epoch on Qwen3-14B).
- Local model load on M4 Max MPS: 1-2 min.
- 10 generations (5 base + 5 tuned): ~10-30 min at `max_new_tokens=1024`; cached to disk, so a re-run with a complete cache is instant.
- Deterministic `lingua` scoring: instant, no network.

Results land at <https://wandb.ai/wandb-smle/jb_serverless_sft_text2sql>.
