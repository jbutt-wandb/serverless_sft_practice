# Serverless SFT: Math-Reasoning Specialization

Two short tutorial notebooks that specialize `Qwen/Qwen3.6-27B` on math-reasoning
trajectories via [OpenPipe ART's serverless backend](https://art.openpipe.ai/fundamentals/sft-training),
then measure the improvement with an LLM-as-judge accuracy eval. No local GPU
required — training runs on W&B-managed GPUs, the LoRA adapter is saved as a
W&B Artifact, and inference is served through the W&B Inference
OpenAI-compatible endpoint.

`Qwen/Qwen3.6-27B` already emits `<think>...</think>` reasoning blocks natively,
so the tutorial's success signal isn't the presence of thinking — it's a
**held-out math-accuracy delta between the base model and the tuned adapter**.

The data recipe (75% math reasoning / 25% general chat) is ported from
[Unsloth's Qwen3 14B notebook](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_%2814B%29.ipynb).

| Notebook | What it does |
|---|---|
| `01_sft_training.ipynb` | Loads `unsloth/OpenMathReasoning-mini` + `mlabonne/FineTome-100k` from HuggingFace, subsets to `N_REASON=750 + N_CHAT=250` for training and `N_EVAL=25` held-out reasoning problems (same `seed=42` shuffle, disjoint slices). Reshapes into chat messages, writes two JSONLs to `data/`, and runs SFT via `art.serverless.backend.ServerlessBackend`. Hands off `last_artifact.txt` and `last_eval_path.txt` to the inference notebook. |
| `02_inference.ipynb` | Loads the trained adapter through ART, compares tuned vs. base output on one qualitative math problem, then runs a full 25-problem accuracy eval. Base and tuned answers are graded in parallel by `moonshotai/Kimi-K2.6` acting as an LLM judge (structured `{correct: bool, reasoning: str}` output). Reports base %, tuned %, delta pp, and renders one disagreement side-by-side with the judge's reasoning. |

Key training config (see `01_sft_training.ipynb`): `epochs=3`, `batch_size=4`,
`peak_lr=2e-4`, linear schedule with `warmup_ratio=0.1`.

## Docs

Two supplementary explainers live under `docs/`:

- [`docs/art_sft_explainer.md`](docs/art_sft_explainer.md) — user-facing config surface: every `train_sft_from_file` parameter, what it does, and suggested values.
- [`docs/art_sft_implementation.md`](docs/art_sft_implementation.md) — code-path trace with file:line refs into the installed ART library. Covers the serverless client path, the local reference implementation (Unsloth service, GRPOTrainer wrapper, `save_checkpoint`), and `deploy_wandb`.

## Prereqs

- Python 3.11 or 3.12
- [`uv`](https://docs.astral.sh/uv/)
- A W&B account with access to the `wandb-smle` entity
- `.env` populated from `.env.example`:
  - `WANDB_API_KEY` — required. Auths both the ART serverless training call and the W&B Inference calls (tuned adapter, base model, and the Kimi judge).
  - `HUGGINGFACEHUB_API_TOKEN` — optional; the two datasets are public.

## Run

```bash
uv sync
uv run jupyter lab
```

Open `01_sft_training.ipynb` first, wait for the run to finish (a fresh
`last_artifact.txt` will be written), then open `02_inference.ipynb`.

Wall-clock rough guide:
- Training: dominated by the serverless training service; typically 20-60 min for the 750-batch/3-epoch config on Qwen3.6-27B.
- Inference qualitative cells: seconds.
- 25-problem LLM-as-judge accuracy eval: ~15-40 min (base + tuned answer calls + 2 judge calls per problem, all `asyncio.gather`ed).

Results land at <https://wandb.ai/wandb-smle/jb_serverless_sft_text2sql>.
