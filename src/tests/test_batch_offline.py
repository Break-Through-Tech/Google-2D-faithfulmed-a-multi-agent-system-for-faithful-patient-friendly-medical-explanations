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

print("\ngrade without named conditions")
check("the named condition's long words come from the focus",
      RB.named_terms("Parasites - Leishmaniasis") == ["parasites", "leishmaniasis"]
      and RB.named_terms("Florid cemento-osseous dysplasia") == ["cemento-osseous", "dysplasia"]
      and RB.named_terms("sleep apnea") == ["apnea"] and RB.named_terms("") == [])
LEISH = "Leishmaniasis is a disease. Leishmaniasis's forms vary. Many leishmaniases exist."
check("a repeated condition name no longer raises the grade",
      RB.grade_without_names(LEISH, ["leishmaniasis"])
      < RB.readability_scores(LEISH)["flesch_kincaid_grade"] - 5)
check("other long words still count",
      RB.grade_without_names("Visceral infection is serious.", ["leishmaniasis"])
      == RB.readability_scores("Visceral infection is serious.")["flesch_kincaid_grade"])
check("whole words only, singular and plural",
      RB.grade_without_names("Pleural disorder. Pleural disorders.", ["disorders"])
      == RB.grade_without_names("Pleural term. Pleural term.", []))
SC = RB.score("Leishmaniasis is a parasitic disease.", "Leishmaniasis is a disease.",
              "Parasites - Leishmaniasis")
EDGE = RB.score("x", "y")
check("grade 8 means rounds to 8: the cutoff is 8.5, and the strict 8.0 is kept",
      RB.GRADE_CUTOFF == 8.5 and "meets_grade8_strict" in EDGE)
check("score() keeps the official grade and adds the grade without names",
      SC["meets_grade8"] is False and SC["meets_grade8_no_names"] is True
      and SC["named_terms"] == ["parasites", "leishmaniasis"]
      and SC["output_flesch_kincaid_grade"] > SC["output_grade_no_names"])
if B.GOLD.exists():
    check("every test example has its focus, except 135, which has none in the data",
          [e["id"] for e in B.load_examples("test") if not e["focus"]] == ["135"])

print("\nnumeric probe")
check("a thousands separator is not read as two numbers",
      RB.numeric_fidelity("a study of 5070 patients", "a study of 5,070 patients")["numeric_ok"])
check("a changed number is still caught",
      RB.numeric_fidelity("take 500 mg", "take 800 mg")["unsupported_numbers"] == ["800"])
check("a list with commas is still read as separate numbers",
      not RB.numeric_fidelity("on days 1, 2", "on days 1,2,3")["numeric_ok"])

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


build = {"model": FakeLlm(), "rag_mode": "off", "target_grade": 0, "readability_passes": 2,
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
check("each agent records which model answered",
      all(u[a].get("models") for a in ("Extractor", "Verifier", "FinalCheck")))
check("seconds recorded for each agent that called a model, and no loop rows",
      all(isinstance(u[a].get("seconds"), float) for a in
          ("Extractor", "Simplifier", "Verifier", "Readability", "FinalCheck"))
      and not {"RefineLoop", "FinalFixLoop", "FaithfulMed"} & set(u))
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

print("\nablations: build_pipeline(drop=...)")


def agent_names(agent, out=None):
    out = [] if out is None else out
    out.append(agent.name)
    for sub in getattr(agent, "sub_agents", []) or []:
        agent_names(sub, out)
    return out


ABL_SRC = "You have high blood pressure. Take metformin 500 mg twice a day. You have no chest pain."
base = {"model": FakeLlm(), "rag_mode": "off", "simplifier_llm_fn": simplifier_llm_fn,
        "readability_generate_fn": readability_fn}
for d, gone, stand_in in [("extractor", "Extractor", "SentenceAtoms"),
                          ("simplifier", "Simplifier", "DraftFromAtoms"),
                          ("verifier", "Verifier", None),
                          ("readability", "Readability", "DraftIsFinal"),
                          ("finalcheck", "FinalCheck", None)]:
    names = agent_names(P.build_pipeline(**base, drop=(d,)))
    check(f"drop {d}: {gone} removed" + (f", {stand_in} in its place" if stand_in else ""),
          gone not in names and (stand_in is None or stand_in in names))
full = agent_names(P.build_pipeline(**base))
check("no drop: the full pipeline, no stand-ins",
      not {"SentenceAtoms", "DraftFromAtoms", "DraftIsFinal"} & set(full)
      and {"Extractor", "Simplifier", "Verifier", "Readability", "FinalCheck"} <= set(full))
try:
    P.build_pipeline(**base, drop=("verifer",))
    check("a misspelled ablation is refused", False)
except ValueError:
    check("a misspelled ablation is refused", True)

ex = {"id": "1", "source": ABL_SRC}
r = RB.run_pipeline_example(ex, {**base, "drop": ("extractor",)})
atoms = json.loads(r["state"]["atoms"])
check("no extractor: one atom per source sentence, no model call for it",
      [a_["text"] for a_ in atoms] == [
          "You have high blood pressure.", "Take metformin 500 mg twice a day.",
          "You have no chest pain."] and "Extractor" not in r["usage_by_agent"])
r = RB.run_pipeline_example(ex, {**base, "drop": ("simplifier",)})
check("no simplifier: the draft is the atoms joined, no definitions, no Simplifier call",
      r["state"]["draft"] == "metformin 500 mg twice daily."
      and r["state"]["definitions"].startswith("No glossary")
      and "Simplifier" not in r["usage_by_agent"])
r = RB.run_pipeline_example(ex, {**base, "drop": ("verifier",)})
check("no verifier: no Verifier or Refiner calls, the run still checks the final text",
      not {"Verifier", "Refiner"} & set(r["usage_by_agent"]) and "FinalCheck" in r["usage_by_agent"])
r = RB.run_pipeline_example(ex, {**base, "drop": ("readability",)})
check("no readability: the final text is the checked draft",
      r["error"] is None and r["output"] == r["state"]["draft"]
      and "Readability" not in r["usage_by_agent"])
r = RB.run_pipeline_example(ex, {**base, "drop": ("finalcheck",)})
check("no finalcheck: no final check calls, needs_review not set",
      r["error"] is None and "FinalCheck" not in r["usage_by_agent"]
      and r["needs_review"] is None)

print("\njudge")
import judge as J  # noqa: E402

reply = """```json
{"claims": [{"claim": "Metformin treats type 2 diabetes.", "label": "supported"},
            {"claim": "Diabetes means high blood sugar.", "label": "background", "why": "glossary"},
            {"claim": "Your doctor will check you.", "label": "unsupported", "why": "added"},
            {"claim": "It might cause low sugar.", "label": "weird"}],
 "omissions": ["the 500 mg dose"]}
```"""
j = J.parse_judgment(reply)
sc = J.summarize_judgment(j)
check("parses fenced JSON; an unknown label counts as unsupported",
      [c["label"] for c in j["claims"]] == ["supported", "background", "unsupported", "unsupported"])
check("scores: not faithful, claim_support 2/4, 1 omission",
      sc["faithful"] is False and sc["claim_support"] == 0.5 and sc["n_omissions"] == 1)
check("an all-supported judgment is faithful",
      J.summarize_judgment({"claims": [{"claim": "x", "label": "supported", "why": ""}],
                            "omissions": []})["faithful"] is True)
check("an unreadable reply is None", J.parse_judgment("I think it is fine.") is None)
check("baseline gets no allowed background",
      J.background_for({"output": "x"}) == "(none)")
check("a pipeline run's retrieved definitions are its allowed background",
      J.background_for({"state": {"definitions": "- Fever: a high temperature"}})
      == "- Fever: a high temperature")
check("an ablated Simplifier gets no allowed background",
      J.background_for({"state": {"definitions": "No glossary definitions were used."}})
      == "(none)")

PROMPTS = []


def fake_judge(prompt):
    PROMPTS.append(prompt)
    return {"text": json.dumps({"claims": [{"claim": "c", "label": "supported"}],
                                "omissions": []}),
            "usage": {"input": 10, "output": 5, "thinking": 3}}


res = J.judge_one(SOURCE, {"output": GOOD}, fake_judge)
check("judge_one: scores and usage come back", res["error"] is None
      and res["scores"]["faithful"] and res["usage"]["thinking"] == 3)
check("the judge sees the source and the output", SOURCE in PROMPTS[-1] and GOOD in PROMPTS[-1])
bad = J.judge_one(SOURCE, {"output": GOOD}, lambda p: {"text": "no json"}, retries=2, base_delay=0)
check("an unreadable judge reply is retried, then recorded as an error",
      bad["error"].startswith("unreadable"))

with tempfile.TemporaryDirectory() as tmp:
    J.JUDGE_DIR = Path(tmp) / "judge"
    rf = Path(tmp) / "baseline__fake__default.jsonl"
    rf.write_text("".join(json.dumps({"id": i, "output": GOOD, "error": None}) + "\n"
                          for i in ("1", "2", "3")))
    srcs = {i: SOURCE for i in ("1", "2", "3")}
    quiet = lambda *a: None  # noqa: E731
    c = J.judge_file(rf, srcs, fake_judge, "fake", sleep_s=0, log=quiet, votes=1)
    n_before = len(PROMPTS)
    c2 = J.judge_file(rf, srcs, fake_judge, "fake", sleep_s=0, log=quiet, votes=1)
    check("judges each output once; a second run judges nothing",
          c["ok"] == 3 and c2["ok"] == 0 and len(PROMPTS) == n_before)
    js = J.judged_summary(rf)
    check("summary: 3 judged, 100% faithful", js["judged"] == 3 and js["faithful"] == 100.0)
    c3 = J.judge_file(rf, srcs, fake_judge, "fake", sleep_s=0, log=quiet)
    check("votes: the default tops each output up to 3 judgments",
          J.VOTES == 3 and c3["ok"] == 6 and J.judged_summary(rf)["votes"] == 3.0)
    # Flip the newest two votes on example 1 to unfaithful: the majority decides.
    jp = J.judge_path(rf)
    rows = [json.loads(x) for x in jp.read_text().splitlines()]
    for r in [r for r in rows if r["id"] == "1"][-2:]:
        r["scores"]["faithful"] = False
    jp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    jd = J.read_judgments(rf)
    check("votes: 2 of 3 unfaithful makes the output unfaithful",
          jd["1"]["faithful_majority"] is False and jd["2"]["faithful_majority"] is True
          and round(J.judged_summary(rf)["faithful"], 1) == 66.7)
    check("votes: a tie is not faithful", J.majority([True, False]) is False
          and J.majority([True, True, False]) is True)
    with rf.open("a") as fh:   # example 3 is rerun with a new output
        fh.write(json.dumps({"id": "3", "output": GOOD + " More.", "error": None}) + "\n")
    check("votes on an older output of the same example are not counted",
          "3" not in J.read_votes(rf) and J.judged_summary(rf)["judged"] == 2)
    real_sha = J.PROMPT_SHA
    J.PROMPT_SHA = "changed"
    check("a changed judge prompt makes old judgments stale", J.judged_summary(rf)["judged"] == 0)
    J.PROMPT_SHA = real_sha

check("Cohen's kappa: perfect agreement is 1", J.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0)
check("Cohen's kappa: a known value", round(J.cohen_kappa(
    [1, 1, 1, 0, 0, 1, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1, 1, 1, 1, 0]), 3) == 0.583)

print("\nprompt fixes")
_, _, sys_record, _ = S.prepare([{"text": "PURA syndrome causes low muscle tone"}], rag_mode="off")
_, _, sys_general, _ = S.prepare([{"text": "PURA syndrome causes low muscle tone"}], rag_mode="off",
                                 source_kind="general")
check("fix 1: general sources get the general-information rules; patient records do not",
      "GENERAL HEALTH INFORMATION" in sys_general and "GENERAL HEALTH INFORMATION" not in sys_record)
check("fix 1: the general rules forbid telling the reader they have the condition",
      'Never write "You have..."' in sys_general)
try:
    S.prepare([{"text": "x"}], rag_mode="off", source_kind="patient")
    check("fix 1: an unknown source_kind is refused", False)
except ValueError:
    check("fix 1: an unknown source_kind is refused", True)
gp = P.build_pipeline(model=FakeLlm(), rag_mode="off", simplifier_llm_fn=simplifier_llm_fn,
                      readability_generate_fn=readability_fn, source_kind="general")
check("fix 1: build_pipeline passes source_kind to the Simplifier",
      gp.sub_agents[1].source_kind == "general"
      and P.build_pipeline(**base).sub_agents[1].source_kind == "record")
GEN_SEEN = []
r = RB.run_pipeline_example({"id": "1", "source": SOURCE},
                            {**base, "source_kind": "general",
                             "simplifier_llm_fn": lambda sy, us: (GEN_SEEN.append(sy),
                                                                  simplifier_llm_fn(sy, us))[1]})
check("fix 1: in a run, the Simplifier's model receives the general rules",
      r["error"] is None and GEN_SEEN and "GENERAL HEALTH INFORMATION" in GEN_SEEN[0])
check("fix 2: Readability no longer teaches adding 'your doctor'",
      "Your doctor will check" not in R.PROMPT and "Never add who does something" in R.PROMPT)
check("fix 3: definitions go in their own short sentence",
      "separate short sentence" in S.SYSTEM_PROMPT)
check("fix 4: the Simplifier aims for grade 6; the pass mark stays 8",
      S.TARGET_GRADE == 6 and "about a 6th-grade reading level" in sys_record
      and R.TARGET_GRADE == 8.0)
check("fix 5: both prompts keep the source's certainty words",
      '"can" stays "can"' in S.SYSTEM_PROMPT and '"can" stays "can"' in R.PROMPT)

check("glossary-only: general sources may explain a term only from the GLOSSARY",
      "never write a meaning from your own knowledge" in S.GENERAL_INFO_RULES
      and "never write a meaning" not in S.SYSTEM_PROMPT)
check("same-meaning swaps only, in both prompts",
      '"development" is not "growth"' in S.GENERAL_INFO_RULES
      and '"development" is not "growth"' in R.PROMPT)
check("Readability keeps the subject when it splits a sentence",
      "each new sentence keeps what it is about" in R.PROMPT)
def _readability_step(agent):
    return next(a for a in agent.sub_agents if a.name == "Readability")
check("Readability allows 3 passes by default, and the limit is a pipeline setting",
      _readability_step(P.build_pipeline(**{**build, "readability_passes": 3})).max_passes == 3
      and _readability_step(P.build_pipeline(**build)).max_passes == 2
      and P.Readability(name="R").max_passes == 3)
import extractor_agent as EX  # noqa: E402
check("splitting: the Extractor writes list items as full facts naming what they belong to",
      "Chest tightness is a symptom of pneumothorax" in EX.PROMPT
      and "stays one fact" in EX.PROMPT)
check("splitting: the Simplifier keeps each atom's subject; shared statements stay together",
      "Every sentence keeps what its atom is about" in S.GENERAL_INFO_RULES)
check("splitting: Readability never splits a statement about several things",
      "Never split a statement about several things together" in R.PROMPT)

print("\ndev set")
if B.DEV.exists():
    dev = B.load_examples("dev")
    check("30 dev examples, frozen by SHA", len(dev) == 30 and all(e["id"].startswith("dev-") for e in dev))
    test_ids = {e["id"] for e in B.load_examples("test")} if B.GOLD.exists() else set()
    check("no dev id is a test id", not test_ids & {e["id"] for e in dev})
else:
    print("  SKIP  data/dev/dev_set.json not built (python src/eval/make_dev_set.py)")
check("dev results go in their own folder", RB.out_dir_for("dev") == RB.OUT_DIR / "dev"
      and RB.out_dir_for("test") == RB.OUT_DIR)
check("dev judgments go in their own folder",
      J.judge_path(RB.OUT_DIR / "dev" / "x.jsonl") == J.JUDGE_DIR / "dev" / "x.jsonl")
try:
    B.load_examples("train")
    check("an unknown dataset is refused", False)
except ValueError:
    check("an unknown dataset is refused", True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
