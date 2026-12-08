"""Offline tests for the Streamlit demo (src/demo/app.py). No API calls.

    python src/tests/test_demo_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "demo"))
import demo_progress as DP  # noqa: E402

PASSED = FAILED = 0


def check(name, ok):
    global PASSED, FAILED
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    PASSED, FAILED = PASSED + bool(ok), FAILED + (not ok)


print("steps")
check("five steps, in the sketch's order",
      [s[1] for s in DP.STEPS] == ["Extractor", "Simplifier", "Verifier", "Readability", "Final Check"])
check("every working agent of the pipeline belongs to a step",
      {"Extractor", "Simplifier", "Verifier", "Refiner", "Readability", "FinalCheck",
       "FinalRefiner", "FinalRecheck"} <= set(DP.AGENTS))

p = DP.new_progress()
check("all steps wait at the start", {v["status"] for v in p.values()} == {"waiting"})
DP.apply_event(p, {"kind": "start", "agent": "Extractor"})
check("the Extractor runs (glows) when it starts", p["extractor"]["status"] == "running")
DP.apply_event(p, {"kind": "end", "agent": "Extractor", "seconds": 12.34})
DP.apply_event(p, {"kind": "start", "agent": "Simplifier"})
check("the next step starting marks the previous one done",
      p["extractor"]["status"] == "done" and p["simplifier"]["status"] == "running"
      and p["extractor"]["seconds"] == 12.3)
DP.apply_event(p, {"kind": "start", "agent": "FaithfulMed"})
DP.apply_event(p, {"kind": "start", "agent": "RefineLoop"})
check("the pipeline and its loops are not steps", p["simplifier"]["status"] == "running")
DP.apply_event(p, {"kind": "start", "agent": "Verifier"})
DP.apply_event(p, {"kind": "start", "agent": "Refiner"})
check("the Refiner glows as part of the Verifier step, with what it is doing",
      p["verifier"]["status"] == "running" and "Fixing" in p["verifier"]["doing"])
DP.apply_event(p, {"kind": "start", "agent": "FinalCheck"})
check("a step the run went past without starting is shown as not needed",
      p["readability"]["status"] == "skipped" and p["verifier"]["status"] == "done")
DP.apply_event(p, {"kind": "finished"})
check("finished: nothing glows any more", all(v["status"] in ("done", "skipped") for v in p.values()))

html = DP.timeline_html(DP.apply_event(DP.new_progress(), {"kind": "start", "agent": "Readability"}))
check("the running step gets the glow class in its own colour",
      f'class="fm-step running" style="--c:{DP.COLORS["readability"]}"' in html and "@keyframes fm-glow" in html)
check("waiting steps show their number, done steps a tick",
      '<div class="fm-dot">5</div>' in html and "&#10003;" in DP.timeline_html(
          DP.apply_event(DP.new_progress(), {"kind": "finished"}) | {"extractor":
          {"status": "done", "seconds": 3, "doing": ""}}))
check("labels are escaped", "&lt;" in DP.timeline_html({**DP.new_progress(), "extractor":
      {"status": "running", "seconds": 0, "doing": "<b>"}}))

check("five different step colours", len(set(DP.COLORS.values())) == 5 and set(DP.COLORS) == {k for k, *_ in DP.STEPS})
check("'grade 8' cannot break across lines", "grade&nbsp;8" in DP.timeline_html(DP.new_progress()))
print("\npage (Streamlit AppTest, no API calls)")
try:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "src" / "demo" / "app.py"), default_timeout=60).run()
    check("the page renders without an error", not at.exception)
    check("one text box, one main button, the source-type choice",
          len(at.text_area) == 1 and any(b.label == "Simplify text" for b in at.button)
          and len(at.radio) == 1)
    next(b for b in at.button if b.label.startswith("Try a clinical")).click().run()
    check("an example fills the text box and sets the source type",
          "metformin" in at.text_area[0].value and at.radio[0].value == "record")
    at.text_area[0].set_value("").run()
    next(b for b in at.button if b.label == "Simplify text").click().run()
    check("an empty text box asks for text instead of calling the model",
          any("Paste some text" in w.value for w in at.warning) and not at.exception)
except ImportError:
    print("  SKIP  streamlit not installed")

print(f"\n{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
