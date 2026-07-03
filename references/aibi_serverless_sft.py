"""
Serverless SFT training script with post-run Weave Evaluations.

Runs the serverless SFT job N times (user-specified). After each run,
evaluates the fine-tuned model using W&B Weave EvaluationLogger with
five scorers:

  1. ChartCountScorer      — counts ECharts DOM container instances in the HTML
  2. HtmlClosingTagScorer  — checks for a closing </html> tag
  3. JsErrorScorer         — detects JavaScript errors via Playwright (headless)
  4. TokenCountScorer      — logs input, output, and total token counts
  5. LatencyScorer         — logs wall-clock latency in seconds

The evaluation calls the HTML-report generation step directly (no DB or SQL
needed) using a small set of hard-coded eval prompts and synthetic data so
that the eval loop is self-contained.

Usage:
    python aibi_serverless_sft_11.py --run-name aibi-ssft-011 --num-loops 3
    python aibi_serverless_sft_11.py              # 1 loop, default run name
"""

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import sys
import tempfile
import time
from datetime import datetime as dt
from typing import List

import wandb
import weave
from weave import EvaluationLogger

import art
from art.serverless.backend import ServerlessBackend
from art.utils.sft import train_sft_from_file

from pydantic import BaseModel, Field
from typing import List as TList

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from openai import OpenAI
import anthropic
from bs4 import BeautifulSoup

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.env"))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("aibi-sft-evals")

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class GeneratedReport(BaseModel):
    html: str = Field(
        description=(
            "A complete valid HTML5 document beginning with an html tag "
            "and ending with a closing html tag. Contains an Apache ECharts "
            "interactive chart and a styled summary data table."
        )
    )
    chart_types: TList[str] = Field(default_factory=list)
    chart_rationales: TList[str] = Field(default_factory=list)
    title: str = Field(description="Short underscore-separated report title.")


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def get_llm(modelname: str):
    if modelname.startswith("wandb"):
        return ChatOpenAI(
            model=modelname,
            max_retries=2,
            api_key=os.getenv("WANDB_API_KEY"),
            base_url="https://api.training.wandb.ai/v1",
            default_headers={"OpenAI-Project": "wandb-pmm/aibi-agent-sft"},
            max_tokens=50000,
        )
    elif any(modelname.startswith(p) for p in (
        "OpenPipe", "meta-llama", "ibm-granite", "Qwen",
        "moonshot", "openai", "google", "microsoft", "deepseek",
    )):
        return ChatOpenAI(
            model=modelname,
            max_retries=2,
            api_key=os.getenv("WANDB_API_KEY"),
            base_url="https://api.inference.wandb.ai/v1",
            default_headers={"OpenAI-Project": "wandb-pmm/aibi-agent-sft"},
        )
    elif modelname.startswith("claude"):
        return ChatAnthropic(model=modelname, max_tokens=16000)
    elif modelname.startswith("gemini"):
        return ChatGoogleGenerativeAI(model=modelname)
    else:
        return ChatOpenAI(model=modelname, max_retries=5)


# ---------------------------------------------------------------------------
# JSON cleaning helpers
# ---------------------------------------------------------------------------

def clean_json_for_javascript(json_string: str) -> str:
    import ast
    try:
        obj = ast.literal_eval(json_string)
    except (ValueError, SyntaxError):
        obj = json.loads(json_string)
    return json.dumps(obj, ensure_ascii=False, indent=2)


def clean_json_for_javascript_inline(json_string: str) -> str:
    import ast
    try:
        obj = ast.literal_eval(json_string)
    except (ValueError, SyntaxError):
        obj = json.loads(json_string)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def extract_html_fragment(s: str) -> str:
    if not s:
        return ""
    start = s.find("<html")
    end   = s.rfind("</html>")
    if start != -1 and end != -1 and end > start:
        return s[start: end + len("</html>")]
    return s


# ---------------------------------------------------------------------------
# HTML report prompts
# ---------------------------------------------------------------------------

HTML_REPORT_SYSTEM_PROMPT = """You are an expert data visualization engineer.
Given a user request and JSON query results, produce a complete, self-contained
interactive HTML5 report.  Use Apache ECharts (loaded from CDN) for the primary
chart and include a styled summary table.  The document must start with <html>
and end with </html>.  Return valid JSON matching the required schema — no
markdown fences, no commentary outside the JSON."""

HTML_REPORT_USER_PROMPT = """# User Request
{request}

# Data (JSON)
{data}

Generate a complete HTML5 report with an interactive ECharts chart and a
summary table.  Embed all JavaScript inline.  The page must open without errors
in a browser.  Return structured JSON only."""


# ---------------------------------------------------------------------------
# HTML generation — returns html plus token usage
# ---------------------------------------------------------------------------

def generate_html_report_direct(
    model_name: str,
    user_prompt: str = "",
    request: str = "",
    data_json: str = "",
) -> tuple[str, dict]:

    llm = get_llm(model_name).with_structured_output(GeneratedReport)

    # If a full user_prompt is provided, use it directly.
    # Otherwise format request + data through the template.
    if user_prompt:
        user_content = user_prompt
    else:
        user_content = HTML_REPORT_USER_PROMPT.format(
            request=request,
            data=clean_json_for_javascript(data_json),
        )

    messages = [
        {"role": "system", "content": HTML_REPORT_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    raw_response = llm.invoke(messages)

    base_llm   = get_llm(model_name)
    usage_meta = {}
    try:
        raw        = base_llm.invoke(messages)
        usage_meta = raw.response_metadata.get("token_usage") or \
                     raw.response_metadata.get("usage")        or {}
    except Exception:
        pass

    input_tokens  = usage_meta.get("prompt_tokens")  or usage_meta.get("input_tokens")  or 0
    output_tokens = usage_meta.get("completion_tokens") or usage_meta.get("output_tokens") or 0
    total_tokens  = usage_meta.get("total_tokens") or (input_tokens + output_tokens)

    token_usage = {
        "input_tokens":  input_tokens,
        "output_tokens": output_tokens,
        "total_tokens":  total_tokens,
    }

    # Only do the __SQL_RESULT_DATA__ replacement if data_json is present
    response_html = raw_response.html
    if data_json:
        response_html = response_html.replace(
            "__SQL_RESULT_DATA__",
            clean_json_for_javascript_inline(data_json),
        )

    html = extract_html_fragment(response_html)
    return (html if html else response_html), token_usage


# ---------------------------------------------------------------------------
# Playwright-based JS error detection
# ---------------------------------------------------------------------------

_PLAYWRIGHT_SCRIPT = """
import sys, json

def main():
    if len(sys.argv) < 2:
        print("[]"); sys.exit(0)
    html_path = sys.argv[1]
    errors = []
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            def on_err(err):
                errors.append(str(getattr(err, 'stack', None) or err))
            def on_con(msg):
                if msg.type == "error":
                    errors.append("[console.error] " + msg.text)
            page.on("pageerror", on_err)
            page.on("console", on_con)
            page.goto("file://" + html_path, wait_until="networkidle")
            browser.close()
    except Exception as exc:
        print(json.dumps({"playwright_error": str(exc)})); sys.exit(1)
    print(json.dumps(errors)); sys.exit(0)

if __name__ == "__main__":
    main()
"""


def collect_js_errors(html_source: str) -> List[str]:
    import subprocess

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", encoding="utf-8", delete=False
    ) as hf:
        hf.write(html_source)
        html_path = hf.name

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", encoding="utf-8", delete=False
    ) as sf:
        sf.write(_PLAYWRIGHT_SCRIPT)
        script_path = sf.name

    errors: List[str] = []
    try:
        result = subprocess.run(
            [sys.executable, script_path, html_path],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 0:
            parsed = json.loads(result.stdout)
            if isinstance(parsed, list):
                errors = parsed
    except Exception as exc:
        log.warning("JS error collection failed (non-fatal): %s", exc)
    finally:
        for p in (html_path, script_path):
            try:
                os.unlink(p)
            except OSError:
                pass
    return errors


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

TRAINING_CONFIG = {
    "base_model":        "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "entity":            "wandb-pmm",
    "project":           "aibi-agent-sft",
    "num_epochs":        3,
    "max_steps":         -1,
    "learning_rate":     1e-4,
    "batch_size":        1,
    "scheduler":         "cosine",
    "registry_artifact": "wandb-registry-AIBIAgentRegistry/AIBIStyleECharts:v13",
    "num_records":       100,
}

# ---------------------------------------------------------------------------
# Eval configuration
# ---------------------------------------------------------------------------

WEAVE_PROJECT = "wandb-pmm/aibi-agent-sft"

# ---------------------------------------------------------------------------
# Weave eval dataset source.
#
# WEAVE_EVAL_DATASET_REF:        Full Weave ref to the dataset, e.g.:
#   "weave:///wandb-pmm/aibi-agent-sft/object/sft_eval_prompts_01:latest"
#   "weave:///wandb-pmm/other-project/object/my_eval_dataset:v3"
#   Set to None to use the hardcoded EVAL_EXAMPLES list below.
#
# WEAVE_EVAL_USER_PROMPT_FIELD:  The dataset column whose value is the
#   complete user prompt (request + data already combined). This is passed
#   directly to the LLM — no additional templating is applied.
# ---------------------------------------------------------------------------

WEAVE_EVAL_DATASET_REF         = "weave:///wandb-pmm/AIBIAgent/object/oss-base-model-traces:v2"
WEAVE_EVAL_USER_PROMPT_FIELD   = "user_prompt"


def load_eval_examples_from_weave(
    ref: str,
    user_prompt_field: str,
    max_rows: int | None = None,
) -> list[dict]:
    import pandas as pd
    import weave as _weave

    log.info("Loading eval dataset from Weave ref: %s", ref)
    dataset = _weave.ref(ref).get()
    df      = pd.DataFrame(list(dataset.rows))
    df = df[100:120]

    log.info("Dataset shape: %s", df.shape)
    log.info("Columns: %s", df.columns.tolist())

    if max_rows:
        df = df.head(max_rows)

    examples = [
        {"user_prompt": str(row[user_prompt_field])}
        for row in df.to_dict(orient="records")
    ]
    log.info("Loaded %d eval example(s).", len(examples))
    return examples


if WEAVE_EVAL_DATASET_REF:
    try:
        EVAL_EXAMPLES = load_eval_examples_from_weave(
            ref=WEAVE_EVAL_DATASET_REF,
            user_prompt_field=WEAVE_EVAL_USER_PROMPT_FIELD,
            max_rows=10
        )
    except Exception as _exc:
        log.warning(
            "Could not load eval dataset from Weave (%s); falling back to hardcoded examples.",
            _exc,
        )
        EVAL_EXAMPLES = [
            # hardcoded fallback examples here if desired
        ]
else:
    EVAL_EXAMPLES = [
        # hardcoded examples here if desired
    ]

# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_aibi_style_dataset(
    wb_run,
    output_path: str,
    registry_artifact: str,
    num_records: int = -1,
) -> str:
    log.info("Downloading AIBIStyle artifact: %s", registry_artifact)
    csv.field_size_limit(sys.maxsize)

    artifact = wb_run.use_artifact(registry_artifact, type="dataset")
    data_dir = artifact.download()

    csv_path = os.path.join(data_dir, "oss-base-model-traces-001.csv")
    count = 0
    with (
        open(csv_path, newline="", encoding="utf-8") as f_in,
        open(output_path, "w", encoding="utf-8") as f_out,
    ):
        for row in csv.DictReader(f_in):
            if num_records != -1 and count >= num_records:
                break
            system   = row.get("system_prompt", "").strip()
            question = row.get("user_prompt",   "").strip()
            report   = row.get("llm_response",  "").strip()
            if not question or not report:
                continue
            messages = [
                {"role": "system",    "content": system},
                {"role": "user",      "content": question},
                {"role": "assistant", "content": report},
            ]
            f_out.write(json.dumps({"messages": messages}) + "\n")
            count += 1

    log.info(
        "Wrote %d training example(s) to %s%s",
        count,
        output_path,
        f" (capped at {num_records})" if num_records != -1 else "",
    )
    return output_path


# ---------------------------------------------------------------------------
# Resolve a versioned inference name from the ART model artifact
# ---------------------------------------------------------------------------

def resolve_versioned_inference_name(model: art.TrainableModel) -> str:
    """
    Return the inference endpoint name with a concrete artifact version tag
    (e.g. 'aibi-ssft-061-train:v1').

    Tries multiple strategies in order:
      1. api.artifact() without a type constraint — handles any artifact type
         ART may use (e.g. "art_model", "wandb-artifact", "model", etc.)
      2. art_run.logged_artifacts() — in-memory run artifacts
      3. api.artifacts() scan across all types — broadest fallback
    Retries each strategy for up to 90 seconds.
    """
    artifact_name = model.name    # e.g. "aibi-ssft-061-train"
    entity        = model.entity
    project       = model.project

    api           = wandb.Api()
    max_wait      = 90   # total seconds to wait
    poll_interval = 5    # seconds between attempts
    waited        = 0

    log.info(
        "Polling W&B for committed artifact '%s' (up to %ds)…",
        artifact_name, max_wait,
    )

    while waited <= max_wait:

        # ── Strategy 1: fetch by :latest alias without type constraint.
        #    ART may register artifacts under a non-standard type so we omit
        #    the type= argument and let W&B find it by name alone.
        try:
            artifact  = api.artifact(
                name=f"{entity}/{project}/{artifact_name}:latest",
            )
            versioned = f"wandb-artifact:///{entity}/{project}/{artifact_name}:{artifact.version}"
            log.info(
                "Resolved via api.artifact (no type) in %ds: %s",
                waited, versioned,
            )
            return versioned
        except Exception as exc:
            log.info("Strategy 1 miss after %ds (%s)", waited, exc)

        # ── Strategy 2: ART run's in-memory logged_artifacts (may be
        #    available sooner than the public API index).
        try:
            art_run = model._get_wandb_run()
            for a in art_run.logged_artifacts():
                if artifact_name in a.name and ":undefined" not in str(a.version):
                    versioned = f"wandb-artifact:///{entity}/{project}/{artifact_name}:{a.version}"
                    log.info(
                        "Resolved via logged_artifacts in %ds: %s",
                        waited, versioned,
                    )
                    return versioned
        except Exception as exc:
            log.info("Strategy 2 miss after %ds (%s)", waited, exc)

        # ── Strategy 3: scan all artifact types in the project for this name.
        try:
            for art_type in api.artifact_types(project=f"{entity}/{project}"):
                for collection in art_type.collections():
                    if artifact_name in collection.name:
                        versions = list(collection.versions())
                        if versions:
                            versioned = f"wandb-artifact:///{entity}/{project}/{artifact_name}:{versions[0].version}"
                            log.info(
                                "Resolved via artifact_types scan in %ds: %s "
                                "(type=%s)",
                                waited, versioned, art_type.name,
                            )
                            return versioned
        except Exception as exc:
            log.info("Strategy 3 miss after %ds (%s)", waited, exc)

        if waited < max_wait:
            log.info(
                "Artifact '%s' not yet visible; retrying in %ds… (%ds elapsed)",
                artifact_name, poll_interval, waited,
            )
            time.sleep(poll_interval)
        waited += poll_interval

    raise RuntimeError(
        f"Could not resolve a concrete artifact version for '{artifact_name}' "
        f"after {max_wait}s. Strategies tried: api.artifact (no type), "
        f"logged_artifacts, artifact_types scan. "
        f"Check W&B project '{entity}/{project}' manually."
    )


# ---------------------------------------------------------------------------
# Weave Scorers
# ---------------------------------------------------------------------------

class ChartCountScorer(weave.Scorer):
    """
    Counts the number of ECharts chart instances by inspecting the DOM and
    the inline JavaScript.

    Signal A — DOM containers referenced by echarts.init():
        Finds every echarts.init(document.getElementById('...')) or
        echarts.init(document.querySelector('...')) call and counts unique IDs.

    Signal B — echarts.init() call count:
        Counts raw echarts.init( occurrences as a fallback for variable-based
        init patterns (e.g. var el = ...; echarts.init(el)).

    chart_count is max(Signal A, Signal B).
    """

    _RE_INIT_BY_ID = re.compile(
        r"""echarts\s*\.\s*init\s*\(\s*document\s*\.\s*(?:getElementById|querySelector)\s*\(\s*['\"#]?([\w-]+)['\"]?\s*\)""",
        re.IGNORECASE,
    )
    _RE_INIT_ANY = re.compile(r"""echarts\s*\.\s*init\s*\(""", re.IGNORECASE)

    @weave.op(name="ChartCountScorer.score")
    def score(self, html_report: str) -> dict:
        soup = BeautifulSoup(html_report, "html.parser")
        script_text = "\n".join(
            tag.get_text() for tag in soup.find_all("script")
            if not tag.get("src")
        )
        init_ids    = self._RE_INIT_BY_ID.findall(script_text)
        unique_ids  = set(init_ids)
        count_by_id = len(unique_ids)
        count_any   = len(self._RE_INIT_ANY.findall(script_text))
        chart_count = max(count_by_id, count_any)
        has_chart   = chart_count > 0
        log.info(
            "ChartCountScorer: chart_count=%d (by_id=%d ids=%s, any_init=%d)",
            chart_count, count_by_id, sorted(unique_ids), count_any,
        )
        return {
            "chart_count":       chart_count,
            "has_chart":         has_chart,
            "chart_count_by_id": count_by_id,
            "chart_count_any":   count_any,
        }


class HtmlClosingTagScorer(weave.Scorer):
    """Checks whether the HTML output ends with a </html> closing tag."""

    @weave.op(name="HtmlClosingTagScorer.score")
    def score(self, html_report: str) -> dict:
        has_close = html_report.strip().lower().endswith("</html>")
        log.info("HtmlClosingTagScorer: has_closing_tag=%s", has_close)
        return {"has_closing_html_tag": has_close}


class JsErrorScorer(weave.Scorer):
    """Runs the HTML in headless Chromium and counts JS errors."""

    @weave.op(name="JsErrorScorer.score")
    def score(self, html_report: str) -> dict:
        errors = collect_js_errors(html_report)
        count  = len(errors)
        if errors:
            log.info("JsErrorScorer: %d JS error(s) found", count)
            for i, e in enumerate(errors[:3], 1):
                log.info("  JS error %d: %s", i, e.splitlines()[0][:120])
        else:
            log.info("JsErrorScorer: no JS errors detected")
        return {"js_error_count": count, "js_error_free": count == 0}


class TokenCountScorer(weave.Scorer):
    """Logs input, output, and total token counts from the LLM response."""

    @weave.op(name="TokenCountScorer.score")
    def score(self, input_tokens: int, output_tokens: int, total_tokens: int) -> dict:
        log.info(
            "TokenCountScorer: input=%d output=%d total=%d",
            input_tokens, output_tokens, total_tokens,
        )
        return {
            "input_tokens":  input_tokens,
            "output_tokens": output_tokens,
            "total_tokens":  total_tokens,
        }


class LatencyScorer(weave.Scorer):
    """Logs wall-clock latency in seconds for the generation call."""

    @weave.op(name="LatencyScorer.score")
    def score(self, latency_seconds: float) -> dict:
        log.info("LatencyScorer: %.2fs", latency_seconds)
        return {"latency_seconds": latency_seconds}


# ---------------------------------------------------------------------------
# Run one Weave evaluation against a freshly trained model endpoint
# ---------------------------------------------------------------------------

def run_weave_eval(
    inference_model_name: str,
    iter_index: int,
    run_name: str,
) -> None:
    log.info(
        "Starting Weave evaluation — iteration %d, model: %s",
        iter_index,
        inference_model_name,
    )

    weave.init(WEAVE_PROJECT)

    # Eval name mirrors the versioned model name, e.g.:
    #   "aibi-eval__aibi-ssft-061-train:v1"
    model_slug = inference_model_name.split("/")[-1]
    eval_name  = f"aibi-eval__{model_slug}"

    class HTMLReportModel(weave.Model):
        model_name: str

        @weave.op(name="HTMLReportModel.predict")
        def predict(self, user_prompt: str, data: str = "") -> dict:
            html, token_usage = generate_html_report_direct(
                model_name=self.model_name,
                user_prompt=user_prompt,
                data_json=data,
            )
            return {"html_report": html, **token_usage}

    model        = HTMLReportModel(model_name=inference_model_name)
    dataset_rows = [
        {
            "user_prompt": ex.get("user_prompt", ex.get("request", "")),
            "data":        ex.get("data", ""),
        }
        for ex in EVAL_EXAMPLES
    ]
    dataset = weave.Dataset(
        name=f"sft_eval_prompts_{iter_index:02d}",
        rows=dataset_rows,
    )

    eval_logger = EvaluationLogger(
        name=eval_name,
        model=model,
        dataset=dataset,
    )

    html_scorers = [ChartCountScorer(), HtmlClosingTagScorer(), JsErrorScorer()]
    i_total      = 0
    i_success    = 0
    i_error      = 0

    for example in EVAL_EXAMPLES:
        user_prompt = example.get("user_prompt", "")
        request     = example.get("request", "")
        data_json   = example.get("data", "")

        # Use user_prompt if available, fall back to request for log preview
        log_label = (user_prompt or request)[:80]
        log.info("  Eval example: %s", log_label)
        start = time.perf_counter()

        try:
            html_report, token_usage = generate_html_report_direct(
                model_name=inference_model_name,
                user_prompt=user_prompt,
                request=request,
                data_json=data_json,
            )
            latency = time.perf_counter() - start
            success = True
        except Exception as exc:
            log.error("  HTML generation failed: %s", exc)
            html_report = f"<html><body>Error: {exc}</body></html>"
            token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            latency     = time.perf_counter() - start
            success     = False

        output = {
            "html_report":     html_report,
            "success":         success,
            "latency_seconds": latency,
            **token_usage,
        }

        pred_logger = eval_logger.log_prediction(
            inputs={"user_prompt": user_prompt or request, "data": data_json},
            output=output,
        )

        # HTML quality scorers
        for scorer in html_scorers:
            for k, v in scorer.score(html_report=html_report).items():
                pred_logger.log_score(scorer=scorer.__class__.__name__, score=v)

        # Token counts
        for k, v in TokenCountScorer().score(
            input_tokens=token_usage["input_tokens"],
            output_tokens=token_usage["output_tokens"],
            total_tokens=token_usage["total_tokens"],
        ).items():
            pred_logger.log_score(scorer="TokenCountScorer", score=v)

        # Latency
        for k, v in LatencyScorer().score(latency_seconds=latency).items():
            pred_logger.log_score(scorer="LatencyScorer", score=v)

        pred_logger.log_score(scorer="Success", score=int(success))
        pred_logger.finish()

        i_total   += 1
        i_success += int(success)
        i_error   += int(not success)

    eval_logger.log_summary({
        "total":           i_total,
        "success":         i_success,
        "error":           i_error,
        "success_rate":    round(i_success / max(i_total, 1), 3),
        "iter_index":      iter_index,
        "inference_model": inference_model_name,
    })
    log.info(
        "Eval complete — iteration %d | %d/%d succeeded",
        iter_index, i_success, i_total,
    )


# ---------------------------------------------------------------------------
# Single SFT training run (async)
# ---------------------------------------------------------------------------

async def run_single_sft(
    run_name:      str,
    learning_rate: float,
    scheduler:     str,
    iter_index:    int,
    cfg_overrides: dict,
) -> str:
    """
    Execute one serverless SFT run and return the versioned inference endpoint
    name (e.g. 'aibi-ssft-061-train:v1').
    """
    wb_run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", TRAINING_CONFIG["project"]),
        entity=os.environ.get("WANDB_ENTITY",  TRAINING_CONFIG["entity"]),
        name=run_name,
        job_type="sft-training",
    )

    cfg = wb_run.config
    base_model        = cfg.get("base_model",          cfg_overrides.get("base_model",       TRAINING_CONFIG["base_model"]))
    entity            = cfg.get("entity",              TRAINING_CONFIG["entity"])
    project           = cfg.get("project",             TRAINING_CONFIG["project"])
    num_epochs        = int(cfg.get("num_epochs",      TRAINING_CONFIG["num_epochs"]))
    max_steps         = int(cfg.get("max_steps",       TRAINING_CONFIG["max_steps"]))
    learning_rate     = float(cfg.get("learning_rate", learning_rate))
    batch_size        = int(cfg.get("batch_size",      TRAINING_CONFIG["batch_size"]))
    scheduler         = cfg.get("scheduler",           scheduler)
    registry_artifact = cfg.get("registry_artifact",  TRAINING_CONFIG["registry_artifact"])
    num_records       = int(cfg.get("num_records",     TRAINING_CONFIG["num_records"]))

    log.info(
        "Iteration %d — run_name: %s | epochs: %d | max_steps: %s | lr: %g | "
        "batch: %d | scheduler: %s | num_records: %s",
        iter_index, run_name, num_epochs,
        "unlimited" if max_steps == -1 else max_steps,
        learning_rate, batch_size, scheduler,
        "all" if num_records == -1 else num_records,
    )

    temp_dir     = tempfile.mkdtemp(prefix=f"aibi_ssft_{iter_index:02d}_")
    dataset_path = os.path.join(temp_dir, "train.jsonl")
    load_aibi_style_dataset(wb_run, dataset_path, registry_artifact, num_records)
    wb_run.finish()

    backend = ServerlessBackend()
    model   = art.TrainableModel(
        name=run_name + "-train",
        entity=entity,
        project=project,
        base_model=base_model,
    )
    await model.register(backend)

    train_kwargs = dict(
        model=model,
        file_path=dataset_path,
        epochs=num_epochs,
        batch_size=batch_size,
        peak_lr=learning_rate,
        schedule_type=scheduler,
        verbose=True,
    )
    if max_steps != -1:
        train_kwargs["max_steps"] = max_steps

    log.info("Iteration %d — starting serverless SFT training…", iter_index)
    await train_sft_from_file(**train_kwargs)
    log.info("Iteration %d — training complete.", iter_index)

    art_run = model._get_wandb_run()
    inference_name = None
    try:
        art_run.config.update(
            {
                "run_name":      run_name,
                "base_model":    base_model,
                "num_epochs":    num_epochs,
                "max_steps":     max_steps,
                "learning_rate": learning_rate,
                "batch_size":    batch_size,
                "scheduler":     scheduler,
                "num_records":   num_records,
                "iter_index":    iter_index,
            },
            allow_val_change=True,
        )

        inference_name = resolve_versioned_inference_name(model)
        log.info("Iteration %d — model endpoint ready: %s", iter_index, inference_name)
        print(f"\n✅ Iteration {iter_index} training complete. Inference endpoint: {inference_name}")

    finally:
        # Always close the ART run cleanly so W&B records it as "finished"
        # rather than "crashed". finish() is idempotent — safe to call even
        # if the run was already closed internally by ART.
        try:
            art_run.finish()
        except Exception as finish_exc:
            log.warning(
                "Iteration %d — art_run.finish() raised (non-fatal): %s",
                iter_index, finish_exc,
            )

    return inference_name


# ---------------------------------------------------------------------------
# Main async entry point
# ---------------------------------------------------------------------------

async def main_async(
    run_name:      str,
    learning_rate: float,
    scheduler:     str,
    num_loops:     int,
):
    weave.init(WEAVE_PROJECT)

    cfg_overrides: dict = {}
    all_endpoints: List[str] = []

    for iter_index in range(1, num_loops + 1):
        log.info("=" * 60)
        log.info("Starting SFT iteration %d / %d", iter_index, num_loops)
        log.info("=" * 60)

        inference_name = await run_single_sft(
            run_name=run_name,
            learning_rate=learning_rate,
            scheduler=scheduler,
            iter_index=iter_index,
            cfg_overrides=cfg_overrides,
        )
        all_endpoints.append(inference_name)

        log.info("Iteration %d — starting Weave evaluation…", iter_index)
        run_weave_eval(
            inference_model_name=inference_name,
            iter_index=iter_index,
            run_name=run_name,
        )

    print("\n" + "=" * 60)
    print(f"All {num_loops} iteration(s) complete.")
    for i, ep in enumerate(all_endpoints, 1):
        print(f"  {i:02d}  →  {ep}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="AIBI Serverless SFT trainer with Weave evaluations"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="aibi-ssft-011",
        help='Base name for training runs (default: "aibi-ssft-011")',
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=TRAINING_CONFIG["learning_rate"],
        help=f"Peak learning rate (default: {TRAINING_CONFIG['learning_rate']})",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=TRAINING_CONFIG["scheduler"],
        choices=["cosine", "linear", "constant"],
        help=f"LR scheduler type (default: {TRAINING_CONFIG['scheduler']})",
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=1,
        help="Number of SFT training + eval iterations to run (default: 1)",
    )
    args = parser.parse_args()
    asyncio.run(
        main_async(
            run_name=args.run_name,
            learning_rate=args.learning_rate,
            scheduler=args.scheduler,
            num_loops=args.num_loops,
        )
    )


if __name__ == "__main__":
    main()