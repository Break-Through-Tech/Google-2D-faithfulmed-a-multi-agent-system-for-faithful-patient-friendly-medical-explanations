"""Run the baseline or the full pipeline over the frozen examples, one model at a time.

Usage (from the repo root, with the venv; keys come from .env or the environment):
    python src/eval/run_batch.py --system baseline --model gemini-3.5-flash
    python src/eval/run_batch.py --system pipeline --model gemini-3.5-flash --limit 10
    python src/eval/run_batch.py --system pipeline --model gemini-3.5-flash --rag off
    python src/eval/run_batch.py --summary            # one row per results file

Each run appends one JSON line per example to
    results/batch/<system>__<model>__<config>.jsonl
with the output text, readability scores, the numeric probe, latency, the number of
model calls, and tokens (input / output / thinking), split by agent for the pipeline.

Resumable: an example that already has an error-free line in its file is skipped, so
when the quota runs out, run the same command again later and it carries on where it
stopped. A used-up DAILY quota stops the run at once (exit code 2) instead of failing
every remaining example.

Same examples for every row: the frozen MedAESQA set, in file order. --limit N takes the
first N, so two runs with the same --limit compare like with like.

Not here yet: an independent faithfulness judge. The pipeline's own verdict
(needs_review, faithfulness_status) is recorded, but it is not a fair score for the
baseline or across models. Score every file with one fixed judge before comparing
faithfulness.
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO = Path(__file__).resolve().parents[2]
for p in ("src/eval", "src", "src/agents", "notebooks"):
    if str(REPO / p) not in sys.path:
        sys.path.insert(0, str(REPO / p))

import baseline as B  # noqa: E402

OUT_DIR = REPO / "results" / "batch"


# ------------------------------------------------------------------ environment

def load_env(path: Path = REPO / ".env") -> None:
    """Read KEY=value lines from .env without overriding what is already set, then make
    sure both key names are set: ADK reads GOOGLE_API_KEY, the agents GEMINI_API_KEY."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.removeprefix("export ").partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        os.environ.setdefault("GEMINI_API_KEY", key)
        os.environ.setdefault("GOOGLE_API_KEY", key)
    os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# ------------------------------------------------------------------ scoring (no model)

NUM = re.compile(r"\b\d+(?:\.\d+)?\s?%?")
REFUSAL_HINTS = ("i cannot", "i can't", "i'm unable", "i am unable", "as an ai",
                 "i'm not able", "consult a healthcare")


def numeric_fidelity(source: str, output: str) -> dict:
    """Numbers in the output that are not in the source. Same probe as the notebook."""
    norm = lambda s: s.strip().rstrip("%").strip()  # noqa: E731
    src = {norm(x) for x in NUM.findall(source)}
    unsupported = sorted(x for x in NUM.findall(output) if norm(x) not in src)
    return {"unsupported_numbers": unsupported, "numeric_ok": not unsupported}


def refused(text: str) -> bool:
    if not text or len(text.split()) < 15:
        return True
    return any(t in text.strip().lower()[:160] for t in REFUSAL_HINTS)


def readability_scores(text: str) -> dict:
    """The same formulas as notebooks/eval_harness.readability_scores (checked by
    src/tests/test_batch_offline.py), without that module's scikit-learn import."""
    import textstat
    words = max(textstat.lexicon_count(text, removepunct=True), 1)
    return {
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
        "smog_index": textstat.smog_index(text),
        "jargon_density": textstat.difficult_words(text) / words,
        "word_count": words,
    }


def score(source: str, output: str) -> dict:
    out = {"source_" + k: v for k, v in readability_scores(source).items()}
    if output:
        out.update({"output_" + k: v for k, v in readability_scores(output).items()})
        out["meets_grade8"] = out["output_flesch_kincaid_grade"] <= 8.0
    out["refused"] = refused(output)
    out.update(numeric_fidelity(source, output or ""))
    return out


# ------------------------------------------------------------------ token accounting

# Which agent is running, and where to record its model calls. ADK copies the context
# into the worker thread the Simplifier and Readability run in, so their direct
# google-genai calls are attributed to the right agent too.
_AGENT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("agent", default=None)
_USAGE: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("usage", default=None)


def _add(usage: dict, agent: str, tokens: dict, ok: bool = True) -> None:
    row = usage.setdefault(agent, {"calls": 0, "failed_calls": 0,
                                   "input": 0, "output": 0, "thinking": 0})
    row["calls"] += 1
    row["failed_calls"] += 0 if ok else 1
    for k in ("input", "output", "thinking"):
        row[k] += int(tokens.get(k) or 0)


_PATCHED = False


def _count_direct_genai_calls() -> None:
    """Record the Simplifier's and Readability's own Gemini calls.

    They call google-genai's synchronous generate_content themselves, outside ADK, so an
    ADK plugin cannot see them. This wraps that one method; it only records while a
    pipeline example is running and changes nothing about the call. ADK's own agents use
    the async client, which the plugin below counts instead, so nothing is counted twice.
    """
    global _PATCHED
    if _PATCHED:
        return
    from google.genai import models

    original = models.Models.generate_content

    def counted(self, *args, **kwargs):
        usage = _USAGE.get()
        try:
            resp = original(self, *args, **kwargs)
        except Exception:
            if usage is not None:
                _add(usage, _AGENT.get() or "other", {}, ok=False)
            raise
        if usage is not None:
            _add(usage, _AGENT.get() or "other", B._usage_dict(resp.usage_metadata))
        return resp

    models.Models.generate_content = counted
    _PATCHED = True


def _usage_plugin():
    from google.adk.plugins.base_plugin import BasePlugin

    class Usage(BasePlugin):
        """Tags the running agent and records every ADK model call's tokens."""

        def __init__(self):
            super().__init__(name="usage")

        async def before_agent_callback(self, *, agent, callback_context):
            _AGENT.set(agent.name)
            return None

        async def after_model_callback(self, *, callback_context, llm_response):
            usage = _USAGE.get()
            if usage is not None:
                _add(usage, callback_context.agent_name,
                     B._usage_dict(llm_response.usage_metadata))
            return None

        async def on_model_error_callback(self, *, callback_context, llm_request, error):
            usage = _USAGE.get()
            if usage is not None:
                _add(usage, callback_context.agent_name, {}, ok=False)
            return None

    return Usage()


def _total(usage: dict) -> dict:
    keys = ("calls", "failed_calls", "input", "output", "thinking")
    return {k: sum(r.get(k, 0) for r in usage.values()) for k in keys}


# ------------------------------------------------------------------ one example

def run_baseline_example(ex: dict, model: str, generate_fn=None) -> dict:
    res = B.run_baseline(ex["source"], model=model, generate_fn=generate_fn)
    usage = {"Baseline": {"calls": res["calls"], "failed_calls": res["calls"] - (0 if res["error"] else 1),
                          **{k: res["usage"].get(k, 0) for k in ("input", "output", "thinking")}}}
    return {"output": res["output"], "error": res["error"], "latency_s": res["latency_s"],
            "usage_by_agent": usage, "prompt_sha": B.PROMPT_SHA}


async def _run_pipeline_async(source: str, build_kwargs: dict) -> dict:
    from google.adk.runners import InMemoryRunner
    from google.genai import types
    import adk_pipeline as P

    agent = P.build_pipeline(**build_kwargs)   # fresh every example: one parent per agent
    runner = InMemoryRunner(agent=agent, app_name="faithfulmed", plugins=[_usage_plugin()])
    session = await runner.session_service.create_session(
        app_name="faithfulmed", user_id="batch", state=P.new_session_state(source))
    async for _ in runner.run_async(
            user_id="batch", session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text="go")])):
        pass
    st = await runner.session_service.get_session(
        app_name="faithfulmed", user_id="batch", session_id=session.id)
    return dict(st.state)


def _loads(raw, default):
    try:
        return json.loads(raw) if isinstance(raw, str) else (raw or default)
    except json.JSONDecodeError:
        return default


def run_pipeline_example(ex: dict, build_kwargs: dict) -> dict:
    _count_direct_genai_calls()
    usage: dict = {}
    token = _USAGE.set(usage)
    t0 = time.time()
    try:
        state, error = asyncio.run(_run_pipeline_async(ex["source"], build_kwargs)), None
    except Exception as e:  # noqa: BLE001
        state, error = {}, f"{type(e).__name__}: {e}"[:2000]
    finally:
        _USAGE.reset(token)
    latency = round(time.time() - t0, 2)

    readability = _loads(state.get("readability_report"), {})
    if error is None and readability.get("error"):
        # Readability fell back to the unrewritten draft because its model call failed:
        # a degraded result, so it does not count as done and is re-run on resume.
        error = f"Readability: {readability['error']}"[:2000]
    report = _loads(state.get("faithfulness_report"), {})
    simp = _loads(state.get("simplifier_report"), {})
    return {
        "output": state.get("final", ""), "error": error, "latency_s": latency,
        "usage_by_agent": usage,
        "needs_review": state.get("needs_review"),
        "faithfulness_status": report.get("status"),
        "n_atoms": (simp.get("stats") or {}).get("n_atoms"),
        "readability_passes": readability.get("passes_used"),
        "state": {k: state.get(k) for k in ("atoms", "draft", "verdict", "final_verdict",
                                            "definitions", "unexplained_terms")},
    }


# ------------------------------------------------------------------ the batch

def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "-", text).strip("-")


def results_path(system: str, model: str, config: str, out_dir: Path = OUT_DIR) -> Path:
    return out_dir / f"{system}__{slug(model)}__{slug(config)}.jsonl"


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest_by_id(records: list[dict]) -> dict[str, dict]:
    """The newest line per example: a later success replaces an earlier error."""
    return {r["id"]: r for r in records}


def _short_error(error: str) -> str:
    """One readable line: the quota or API message, not ADK's generic help header."""
    m = (re.search(r"Quota exceeded for metric[^\n]*", error)
         or re.search(r"\d{3} [A-Z_]{5,}[^\n]*", error))
    return (m.group(0) if m else " ".join(error.split()))[:220]


def run_batch(system: str, model: str, examples: list[dict], config: str = "default",
              build_kwargs: Optional[dict] = None, generate_fn=None,
              out_dir: Path = OUT_DIR, sleep_s: float = 4.0, log=print) -> dict:
    """Run every example not yet done; append one line each. Returns counts and why it stopped."""
    path = results_path(system, model, config, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {i for i, r in latest_by_id(read_records(path)).items() if not r.get("error")}
    todo = [ex for ex in examples if ex["id"] not in done]
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path
    log(f"{shown}: {len(done)} already done, {len(todo)} to run")

    from thinking import AGENTS, policy, thinking_level
    meta = {"system": system, "model": model, "config": config, "commit": git_commit(),
            "gold_sha256": B.EXPECTED_SHA, "temperature": 0.0, "thinking": policy(),
            "thinking_levels": {a: thinking_level(a) for a in
                                (["baseline"] if system == "baseline" else AGENTS[1:])}}
    counts = {"ok": 0, "error": 0, "skipped": len(done), "stopped": None, "path": str(path)}
    for n, ex in enumerate(todo, 1):
        if system == "baseline":
            res = run_baseline_example(ex, model, generate_fn)
        else:
            res = run_pipeline_example(ex, build_kwargs or {"model": model})
        rec = {"id": ex["id"], **meta, "time": datetime.datetime.now().isoformat(timespec="seconds"),
               **res, "usage": _total(res["usage_by_agent"]),
               "scores": score(ex["source"], res["output"]) if res["output"] else {}}
        with path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

        u = rec["usage"]
        status = "ok " if not rec["error"] else "ERR"
        grade = rec["scores"].get("output_flesch_kincaid_grade")
        log(f"[{n:2d}/{len(todo)}] {status} id={ex['id']:>4}  {rec['latency_s']:6.1f}s  "
            f"{u['calls']:2d} calls  {u['input'] + u['output'] + u['thinking']:6d} tok  "
            f"grade {round(grade, 1) if grade is not None else '-'}"
            + (f"\n        {_short_error(rec['error'])}" if rec["error"] else ""))
        counts["ok" if not rec["error"] else "error"] += 1
        if rec["error"] and B.is_daily_quota_error(rec["error"]):
            counts["stopped"] = "daily quota used up"
            log("Daily quota used up: stopping. Run the same command after it resets "
                "(midnight Pacific) and it picks up from here.")
            break
        if n < len(todo):
            time.sleep(sleep_s)
    return counts


# ------------------------------------------------------------------ summary

def summarize(out_dir: Path = OUT_DIR) -> list[dict]:
    """One row per results file, from the newest line per example."""
    rows = []
    for path in sorted(out_dir.glob("*.jsonl")):
        latest = list(latest_by_id(read_records(path)).values())
        ok = [r for r in latest if not r.get("error")]
        if not latest:
            continue
        first = latest[0]
        sc = [r["scores"] for r in ok if r.get("scores")]
        graded = [s for s in sc if "output_flesch_kincaid_grade" in s]
        mean = lambda xs: round(statistics.mean(xs), 2) if xs else None  # noqa: E731
        pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
        rows.append({
            "system": first["system"], "model": first["model"], "config": first["config"],
            "done": len(ok), "errors": len(latest) - len(ok),
            "fk_grade": mean([s["output_flesch_kincaid_grade"] for s in graded]),
            "pct_grade8": pct([s["meets_grade8"] for s in graded]),
            "numeric_ok": pct([s["numeric_ok"] for s in sc]),
            "refused": pct([s["refused"] for s in sc]),
            "needs_review": pct([bool(r.get("needs_review")) for r in ok])
            if first["system"] == "pipeline" else None,
            "median_s": round(statistics.median([r["latency_s"] for r in ok]), 1) if ok else None,
            "calls": mean([r["usage"]["calls"] for r in ok]),
            "tokens": mean([r["usage"]["input"] + r["usage"]["output"] + r["usage"]["thinking"]
                            for r in ok]),
        })
    return rows


def print_summary(rows: list[dict]) -> None:
    if not rows:
        print(f"No results in {OUT_DIR} yet.")
        return
    cols = ["system", "model", "config", "done", "errors", "fk_grade", "pct_grade8",
            "numeric_ok", "refused", "needs_review", "median_s", "calls", "tokens"]
    fmt = lambda v: "-" if v is None else str(v)  # noqa: E731
    width = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(width[c]) for c in cols))
    print("\nfk_grade, pct_grade8, numeric_ok, refused: means over error-free examples. "
          "calls/tokens: mean per example.\nneeds_review is the pipeline's own verdict, not an "
          "independent faithfulness score.")


# ------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", choices=["baseline", "pipeline"])
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--rag", default="exact", choices=["exact", "exact+related", "off"],
                    help="pipeline only")
    ap.add_argument("--limit", type=int, help="only the first N frozen examples")
    ap.add_argument("--ids", help="comma-separated question ids, instead of --limit")
    ap.add_argument("--thinking", help="thinking policy: guarded (default: only Readability "
                    "capped), default (no cap), minimal/low/medium/high (every call), or "
                    "agent=level pairs. See src/agents/thinking.py")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between examples")
    ap.add_argument("--summary", action="store_true", help="print the results table and exit")
    args = ap.parse_args(argv)

    if args.summary:
        print_summary(summarize())
        return 0
    if not args.system:
        ap.error("--system is required (or use --summary)")

    load_env()
    if args.thinking:
        os.environ["FAITHFULMED_THINKING"] = args.thinking
    from thinking import policy, thinking_level
    thinking_level("baseline")   # refuses an unknown policy before any call is made
    # The baseline only has the one call, so name its file by that call's level: under
    # "guarded" it is not capped and reuses the uncapped results instead of re-running.
    thinking = thinking_level("baseline") if args.system == "baseline" else policy()
    if "/" not in args.model and not os.environ.get("GEMINI_API_KEY"):
        sys.exit('No API key. Put GEMINI_API_KEY=... in .env, or export it.')
    if args.system == "pipeline" and "/" in args.model:
        sys.exit("The pipeline cannot run external (provider/model) models yet: the "
                 "Simplifier and Readability need LiteLLM wrappers first.")

    examples = B.load_examples()
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        examples = [ex for ex in examples if ex["id"] in wanted]
    elif args.limit:
        examples = examples[: args.limit]

    # Each thinking level gets its own file. The model-default level keeps the plain name.
    config = "default" if args.system == "baseline" else f"rag-{args.rag}"
    if thinking != "default":
        config = (f"thinking-{thinking}" if config == "default"
                  else f"{config}_thinking-{thinking}")
    build = {"model": args.model, "rag_mode": args.rag}
    counts = run_batch(args.system, args.model, examples, config=config,
                       build_kwargs=build, sleep_s=args.sleep)
    print(f"\n{counts['ok']} ok, {counts['error']} errors, {counts['skipped']} already done"
          f" -> {counts['path']}")
    print("Results so far:  python src/eval/run_batch.py --summary")
    return 2 if counts["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
