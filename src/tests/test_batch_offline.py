"""Offline test for the baseline function and the batch runner. No API key, no quota.

Run: python src/tests/test_batch_offline.py

What it proves: the baseline prompt is still the notebook's, retries and the daily-quota
stop behave, results are appended and resumed correctly, and a pipeline run records
its model calls and tokens under the right agent, including the Simplifier's and
Readability's own google-genai calls made from a worker thread.
"""
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/eval", "src", "src/agents", "notebooks"):
    sys.path.insert(0, str(ROOT / p))
os.environ.setdefault("GOOGLE_API_KEY", "offline-test-key")

import baseline as B  # noqa: E402
import run_batch as RB  # noqa: E402

passed = failed = 0


def check(name, ok):
    global passed, failed
    passed += bool(ok)
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")


SOURCE = ("Metformin is a first-line medicine for type 2 diabetes. A usual starting dose is "
          "500 mg twice daily. It does not usually cause low blood sugar on its own.")
GOOD = ("Metformin is often the first medicine for type 2 diabetes. People usually start "
        "with 500 mg two times a day. By itself it does not usually cause low blood sugar.")
EXAMPLES = [{"id": str(i), "source": SOURCE} for i in (1, 2, 3)]


def fake_gen(text=GOOD, fail_first=None, always=None):
    """generate_fn for the baseline. fail_first: raise this once. always: raise this always."""
    state = {"n": 0}

    def gen(prompt):
        state["n"] += 1
        if always:
            raise RuntimeError(always)
        if fail_first and state["n"] == 1:
            raise RuntimeError(fail_first)
        return {"text": text, "usage": {"input": 100, "output": 40, "thinking": 7}}
    gen.state = state
    return gen


print("baseline prompt")
nb = json.loads((ROOT / "notebooks" / "baseline_single_gemini.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
nb_prompt = next(c for c in cells if c.startswith('PROMPT = """'))
nb_prompt = nb_prompt.split('"""')[1]
check("matches the notebook's prompt word for word", nb_prompt == B.PROMPT)

print("\nfrozen examples")
if B.GOLD.exists():
    ex = B.load_examples()
    check("40 examples, first is question 116", len(ex) == 40 and ex[0]["id"] == "116")
    # Same rule as the notebook: only 6-9 digit ids are stripped, so 129 and 152 keep
    # brackets that contain a shorter id. Kept identical so the two agree.
    left = sorted({e["id"] for e in ex if "[" in e["source"]})
    check("citations stripped as in the notebook (129 and 152 keep short-id brackets)",
          left == ["129", "152"])
else:
    print("  SKIP  data/medaesqa/medaesqa_v1.json not downloaded")
check("citations stripped and spacing fixed",
      B.strip_citations("Take it daily [12345678]. Or not [1234567, 7654321] .")
      == "Take it daily. Or not.")

print("\nreadability scores")
harness = (ROOT / "notebooks" / "eval_harness.py").read_text()
body = harness.split("def readability_scores")[1].split("\ndef ")[0]
for formula in ('"flesch_kincaid_grade": textstat.flesch_kincaid_grade(text)',
                '"smog_index": textstat.smog_index(text)',
                '"jargon_density": textstat.difficult_words(text) / words',
                '"word_count": words', "max(textstat.lexicon_count(text, removepunct=True), 1)"):
    check(f"same formula as eval_harness: {formula.split(':')[0]}", formula in body)

print("\nrun_baseline")
r = B.run_baseline(SOURCE, generate_fn=fake_gen())
check("returns the text and token usage",
      r["output"] == GOOD and r["error"] is None and r["usage"]["thinking"] == 7)
g = fake_gen(fail_first="503 UNAVAILABLE")
r = B.run_baseline(SOURCE, generate_fn=g, base_delay=0)
check("a busy server is retried, then succeeds", r["error"] is None and r["attempts"] == 2)
g = fake_gen(always="429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")
r = B.run_baseline(SOURCE, generate_fn=g, base_delay=0)
check("a used-up daily quota is not retried", r["error"] and g.state["n"] == 1)
g = fake_gen(always="400 INVALID_ARGUMENT")
r = B.run_baseline(SOURCE, generate_fn=g, base_delay=0)
check("a non-transient error is not retried", r["error"] and g.state["n"] == 1)

print("\nbatch: append, resume, stop")
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    quiet = lambda *a: None  # noqa: E731
    c = RB.run_batch("baseline", "fake-model", EXAMPLES, generate_fn=fake_gen(),
                     out_dir=out, sleep_s=0, log=quiet)
    path = Path(c["path"])
    recs = RB.read_records(path)
    check("one line per example", c["ok"] == 3 and len(recs) == 3)
    check("each line has scores, usage and the run's metadata",
          all("output_flesch_kincaid_grade" in r["scores"] and r["usage"]["calls"] == 1
              and r["gold_sha256"] == B.EXPECTED_SHA and r["prompt_sha"] == B.PROMPT_SHA
              for r in recs))
    check("numeric probe: the dose is kept", all(r["scores"]["numeric_ok"] for r in recs))

    g = fake_gen()
    c = RB.run_batch("baseline", "fake-model", EXAMPLES, generate_fn=g,
                     out_dir=out, sleep_s=0, log=quiet)
    check("a second run skips everything already done", c["skipped"] == 3 and g.state["n"] == 0)

    c = RB.run_batch("baseline", "fake-2", EXAMPLES, out_dir=out, sleep_s=0, log=quiet,
                     generate_fn=fake_gen(always="400 bad request"))
    c = RB.run_batch("baseline", "fake-2", EXAMPLES, generate_fn=fake_gen(),
                     out_dir=out, sleep_s=0, log=quiet)
    latest = RB.latest_by_id(RB.read_records(Path(c["path"])))
    check("examples that errored are re-run, and the success replaces the error",
          c["ok"] == 3 and not any(r["error"] for r in latest.values()))

    g = fake_gen(always="429 Quota exceeded for metric: GenerateRequestsPerDay")
    c = RB.run_batch("baseline", "fake-3", EXAMPLES, generate_fn=g,
                     out_dir=out, sleep_s=0, log=quiet)
    check("a used-up daily quota stops the batch after one example",
          c["stopped"] and c["error"] == 1 and g.state["n"] == 1)

    rows = {r["model"]: r for r in RB.summarize(out)}
    check("summary: one row per file, errors counted",
          rows["fake-model"]["done"] == 3 and rows["fake-3"]["errors"] == 1
          and rows["fake-model"]["pct_grade8"] is not None)

print("\npipeline: calls and tokens recorded per agent")
from google import genai  # noqa: E402
from google.adk.models import BaseLlm, LlmResponse  # noqa: E402
from google.genai import models as genai_models, types  # noqa: E402

VERDICT = json.dumps({"faithful": True, "unsupported_claims": [], "omissions": [],
                      "negation_errors": [], "unexplained_terms": [], "reading_level_ok": True})
ATOMS = json.dumps([{"text": "metformin 500 mg twice daily", "type": "medication",
                     "term": "metformin", "negated": False}])
META = types.GenerateContentResponseUsageMetadata(
    prompt_token_count=100, candidates_token_count=10, thoughts_token_count=5)


class FakeLlm(BaseLlm):
    """Stands in for Gemini in the ADK-run agents (Extractor, Verifier, FinalCheck)."""
    model: str = "fake-model"

    async def generate_content_async(self, llm_request, stream=False):
        si = str(llm_request.config.system_instruction or "")
        reply = ATOMS if si.startswith("Extract every") else VERDICT
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=reply)]),
                          usage_metadata=META)


def fake_genai_call(self, *, model, contents, config=None):
    """The 'server' behind google-genai's sync generate_content, for the two direct callers."""
    simplifier = config is not None and config.system_instruction
    text = (json.dumps({"sentences": [{"text": GOOD, "atom_ids": ["a1"], "glossary_topic_ids": []}]})
            if simplifier else GOOD)
    return SimpleNamespace(text=text, usage_metadata=types.GenerateContentResponseUsageMetadata(
        prompt_token_count=300 if simplifier else 50, candidates_token_count=20))


genai_models.Models.generate_content = fake_genai_call   # RB wraps this, as it would the real one
client = genai.Client(api_key="offline-test-key")


def simplifier_llm_fn(system, user):
    return client.models.generate_content(
        model="fake", contents=user,
        config=types.GenerateContentConfig(system_instruction=system)).text


def readability_fn(prompt):
    return {"text": client.models.generate_content(model="fake", contents=prompt).text,
            "error": None}


build = {"model": FakeLlm(), "rag_mode": "off", "target_grade": 0,
         "simplifier_llm_fn": simplifier_llm_fn, "readability_generate_fn": readability_fn}
res = RB.run_pipeline_example({"id": "1", "source": SOURCE}, build)
u = res["usage_by_agent"]
check("the run finished without an error", res["error"] is None and res["output"])
check("ADK agents' tokens recorded under their own names",
      u.get("Extractor", {}).get("input") == 100 and u.get("Verifier", {}).get("thinking") == 5
      and u.get("FinalCheck", {}).get("calls") == 1)
check("the Simplifier's direct Gemini call is attributed to the Simplifier",
      u.get("Simplifier", {}).get("input") == 300)
# target_grade=0 is never met, so Readability uses both of its passes.
check("Readability's direct Gemini calls (2 passes) are attributed to Readability",
      u.get("Readability", {}).get("calls") == 2 and u["Readability"]["input"] == 100)
check("nothing landed under 'other'", "other" not in u)
check("faithful first time: no Refiner calls", "Refiner" not in u and "FinalRefiner" not in u)
check("the pipeline's own verdict is recorded",
      res["needs_review"] is False and res["faithfulness_status"] == "passed")
check("the total adds up across agents", RB._total(u)["calls"] == 6)

print("\nthinking policy: the right level reaches each agent's calls")
import thinking as TH  # noqa: E402
import simplifier as S  # noqa: E402
import readability_agent as R  # noqa: E402
import adk_pipeline as P  # noqa: E402

SEEN_CFG = []


def capture(self, *, model, contents, config=None):
    SEEN_CFG.append(config)
    text = json.dumps({"sentences": [{"text": GOOD, "atom_ids": ["a1"], "glossary_topic_ids": []}]})
    return SimpleNamespace(text=text, usage_metadata=None)


def _level(cfg):
    tc = getattr(cfg, "thinking_config", None)
    return tc.thinking_level.value if tc is not None else None


def adk_levels(agent, out=None):
    """{agent name: thinking level} for every ADK LlmAgent in the pipeline tree."""
    out = {} if out is None else out
    if getattr(agent, "generate_content_config", None) is not None:
        out[agent.name] = _level(agent.generate_content_config)
    for sub in getattr(agent, "sub_agents", []) or []:
        adk_levels(sub, out)
    return out


genai_models.Models.generate_content = capture
ADK_NAMES = ["Extractor", "Verifier", "Refiner", "FinalCheck", "FinalRefiner", "FinalRecheck"]
EXPECT = {   # policy -> (Simplifier, Readability, baseline, every ADK agent)
    None: (None, "MINIMAL", None, None),          # unset: the guarded default
    "guarded": (None, "MINIMAL", None, None),
    "default": (None, None, None, None),
    "minimal": ("MINIMAL", "MINIMAL", "MINIMAL", "MINIMAL"),
    "simplifier=low": ("LOW", None, None, None),
}
for pol, (want_s, want_r, want_b, want_adk) in EXPECT.items():
    if pol is None:
        os.environ.pop("FAITHFULMED_THINKING", None)
    else:
        os.environ["FAITHFULMED_THINKING"] = pol
    SEEN_CFG.clear()
    S._client = None
    S._make_gemini_llm_fn(("fake",), temperature=0.0)("system", "user")
    R.make_generate_fn(client, models=("fake",))("prompt")
    B.make_generate_fn("fake")("prompt")
    got = [_level(c) for c in SEEN_CFG]
    name = pol or "unset"
    check(f"{name}: Simplifier {want_s}, Readability {want_r}, baseline {want_b}",
          got == [want_s, want_r, want_b])
    adk = P.build_pipeline(model=FakeLlm(), rag_mode="off", simplifier_llm_fn=simplifier_llm_fn,
                           readability_generate_fn=readability_fn)
    levels = adk_levels(adk)
    check(f"{name}: all six ADK agents (checks, Extractor, Refiners) at {want_adk}",
          sorted(levels) == sorted(ADK_NAMES) and set(levels.values()) == {want_adk})
for bad in ("lots", "readability=lots", "reader=minimal"):
    os.environ["FAITHFULMED_THINKING"] = bad
    try:
        TH.thinking_config("readability")
        check(f"refused: {bad}", False)
    except ValueError:
        check(f"refused: {bad}", True)
os.environ.pop("FAITHFULMED_THINKING")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
