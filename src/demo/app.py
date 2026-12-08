"""FaithfulMed demo: paste a medical text, watch the five agents work, read the result.

    streamlit run src/demo/app.py          # from the repo root; the key comes from .env

The pipeline is the same one the leaderboard measures (notebooks/adk_pipeline.py, Gemini
3.5 Flash, the "guarded" thinking setting, up to 3 Readability passes). Each run makes
about 5-10 Gemini calls: about 30-60 seconds and US$0.04.

The pipeline runs in a background thread; its agents report each start and finish to a
queue, and the page redraws the timeline on the left as they arrive, so the step that is
working glows.
"""
from __future__ import annotations

import asyncio
import html
import json
import queue
import sys
import threading
import time
import warnings
from pathlib import Path

import streamlit as st

warnings.filterwarnings("ignore", category=DeprecationWarning)
REPO = Path(__file__).resolve().parents[2]
for sub in ("notebooks", "src", "src/agents", "src/eval", "src/demo"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))
import demo_progress as DP  # noqa: E402

MAX_WORDS = 600   # keeps a run short enough to demo
EXAMPLES = {
    "Health answer": (
        "general",
        "Leishmaniasis is a parasitic disease that is found in parts of the tropics, "
        "subtropics, and southern Europe. Leishmaniasis is caused by infection with "
        "Leishmania parasites, which are spread by the bite of infected sand flies. There "
        "are several different forms of leishmaniasis in people. The most common forms "
        "are cutaneous leishmaniasis, which causes skin sores, and visceral leishmaniasis, "
        "which affects several internal organs (usually spleen, liver, and bone marrow)."),
    "Clinical note": (
        "record",
        "Patient is a 58-year-old male with hypertension and type 2 diabetes. HbA1c 8.2%. "
        "Started metformin 500 mg twice daily. Denies chest pain. Follow up in 3 months."),
}
KINDS = {"general": "General health information", "record": "Patient record"}

st.set_page_config(page_title="FaithfulMed", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 0 !important; max-width: 1160px; }
.fm-header { background: #FFFFFF; border-bottom: 1px solid #E2E8F0;
  margin: 0 -100vw 32px; padding: 22px 100vw 20px; }
.fm-brand { display: flex; align-items: center; gap: 12px; }
.fm-logo { width: 34px; height: 34px; border-radius: 10px; background: #2563EB; color: #FFFFFF;
  display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 18px; }
.fm-wordmark { color: #0F172A; font-size: 28px; font-weight: 700; letter-spacing: -0.6px;
  line-height: 1.2; }
.fm-wordmark span { color: #2563EB; }
.fm-header p { color: #64748B; margin: 6px 0 0 46px; font-size: 14px; }
div[data-testid="stTextArea"] textarea { background: #FFFFFF; border-radius: 14px;
  padding: 18px; font-size: 15px; line-height: 1.6; color: #0F172A; }
div[data-testid="stButton"] button[kind="primary"] { border-radius: 12px; height: 50px;
  font-size: 15px; font-weight: 600; letter-spacing: .1px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, .08), 0 4px 12px rgba(37, 99, 235, .18); }
div[data-testid="stButton"] button[kind="secondary"] { border-radius: 999px; background: #FFFFFF;
  color: #334155; font-weight: 500; }
div[data-testid="stButton"] button[kind="secondary"]:hover { border-color: #2563EB; color: #2563EB; }
.fm-result { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
  padding: 22px 26px; font-size: 16.5px; line-height: 1.7; color: #0F172A;
  box-shadow: 0 1px 2px rgba(15, 23, 42, .04), 0 8px 24px rgba(15, 23, 42, .05); }
.fm-result p { margin: 0 0 10px; }
.fm-result p:last-child { margin: 0; }
.fm-badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 600;
  font-size: 12.5px; vertical-align: middle; }
.fm-ok { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.fm-review { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.fm-running { color: #64748B; font-size: 14px; padding: 6px 2px; }
div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
  padding: 12px 16px; min-height: 118px; }
</style>
<div class="fm-header"><div class="fm-brand"><div class="fm-logo">F</div>
<div class="fm-wordmark">Faithful<span>Med</span></div></div>
<p>Medical text in plain language &middot; checked against the source</p></div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ the pipeline, in a thread

@st.cache_resource(show_spinner="Loading the pipeline...")
def load_pipeline():
    import run_batch as RB
    RB.load_env()
    import adk_pipeline as P
    return P


def run_in_thread(P, source: str, source_kind: str, events: queue.Queue) -> None:
    """Run the pipeline once; send start/end events, then "finished" (or "error")."""
    from google.adk.plugins.base_plugin import BasePlugin
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    class Live(BasePlugin):
        def __init__(self):
            super().__init__(name="live")
            self.started: dict = {}

        async def before_agent_callback(self, *, agent, callback_context):
            self.started[agent.name] = time.time()
            events.put({"kind": "start", "agent": agent.name})

        async def after_agent_callback(self, *, agent, callback_context):
            t0 = self.started.pop(agent.name, time.time())
            events.put({"kind": "end", "agent": agent.name, "seconds": time.time() - t0})

    async def go() -> dict:
        agent = P.build_pipeline(source_kind=source_kind)   # fresh each run
        runner = InMemoryRunner(agent=agent, app_name="faithfulmed", plugins=[Live()])
        session = await runner.session_service.create_session(
            app_name="faithfulmed", user_id="demo", state=P.new_session_state(source))
        async for _ in runner.run_async(
                user_id="demo", session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        done = await runner.session_service.get_session(
            app_name="faithfulmed", user_id="demo", session_id=session.id)
        return dict(done.state)

    try:
        events.put({"kind": "finished", "state": asyncio.run(go())})
    except Exception as e:  # noqa: BLE001  shown on the page
        events.put({"kind": "error", "error": f"{type(e).__name__}: {e}"})


def grade(text: str) -> float:
    import textstat
    return round(textstat.flesch_kincaid_grade(text), 1)


def loads(raw, default):
    try:
        return json.loads(raw) if isinstance(raw, str) else (raw or default)
    except json.JSONDecodeError:
        return default


# ------------------------------------------------------------------ page

if "progress" not in st.session_state:
    st.session_state.progress = DP.new_progress()
    st.session_state.result = None
    st.session_state.source = ""
    st.session_state.kind = "general"

left, right = st.columns([1, 2.3], gap="large")
with left:
    timeline = st.empty()
    timeline.markdown(DP.timeline_html(st.session_state.progress), unsafe_allow_html=True)

with right:
    ex_cols = st.columns([1, 1, 1.2])
    for col, name in zip(ex_cols, EXAMPLES):
        if col.button(f"Try a {name.lower()}", key=f"ex-{name}", width="stretch"):
            st.session_state.kind, st.session_state.source = EXAMPLES[name]
            st.session_state.result = None
            st.session_state.progress = DP.new_progress()
            st.rerun()
    source = st.text_area("Medical text", key="source", height=300,
                          label_visibility="collapsed",
                          placeholder="Paste a medical text here: a health answer, a "
                                      "discharge note, test results...")
    st.radio("This text is", list(KINDS), key="kind", format_func=KINDS.get,
             horizontal=True,
             help="General information is kept general. A patient record is rewritten "
                  "in the second person, addressed to the patient it describes.")
    go_clicked = st.button("Simplify text", type="primary", width="stretch")
    status = st.empty()
    output = st.container()

if go_clicked:
    words = len(source.split())
    if not words:
        status.warning("Paste some text first, or pick an example.")
    elif words > MAX_WORDS:
        status.warning(f"That is {words} words. For the demo, keep it under {MAX_WORDS}.")
    else:
        P = load_pipeline()
        progress = DP.new_progress()
        st.session_state.result = None
        timeline.markdown(DP.timeline_html(progress), unsafe_allow_html=True)
        events: queue.Queue = queue.Queue()
        worker = threading.Thread(target=run_in_thread,
                                  args=(P, source, st.session_state.kind, events), daemon=True)
        t0 = time.time()
        worker.start()
        finished, ran = None, {}
        while finished is None:
            changed = False
            while True:
                try:
                    ev = events.get_nowait()
                except queue.Empty:
                    break
                if ev["kind"] in ("finished", "error"):
                    finished = ev
                    if ev["kind"] == "finished":
                        DP.apply_event(progress, ev)
                    changed = True
                    break
                DP.apply_event(progress, ev)
                if ev["kind"] == "start":
                    ran[ev["agent"]] = ran.get(ev["agent"], 0) + 1
                changed = True
            if changed:   # redraw only on a change, so the glow is not restarted
                timeline.markdown(DP.timeline_html(progress), unsafe_allow_html=True)
            if finished is None:
                status.markdown(f'<div class="fm-running">Working&hellip; '
                                f'{time.time() - t0:.0f} s</div>', unsafe_allow_html=True)
                time.sleep(0.3)
        status.empty()
        st.session_state.progress = progress
        if finished["kind"] == "error":
            st.session_state.result = {"error": finished["error"]}
        else:
            st.session_state.result = {"state": finished["state"], "source": source,
                                       "seconds": time.time() - t0, "ran": ran}

result = st.session_state.result
if result:
    with output:
        if "error" in result:
            st.error(f"The pipeline stopped: {result['error'][:400]}")
        else:
            state = result["state"]
            final = state.get("final", "")
            report = loads(state.get("faithfulness_report"), {})
            ok = report.get("status") in ("passed", "fixed") and not state.get("needs_review")
            badge = ('<span class="fm-badge fm-ok">Checked against the source</span>' if ok
                     else '<span class="fm-badge fm-review">Needs a person to review</span>')
            st.markdown(f"#### Plain-language version &nbsp; {badge}", unsafe_allow_html=True)
            paragraphs = "".join(f"<p>{html.escape(p.strip())}</p>"
                                 for p in final.split("\n") if p.strip())
            st.markdown(f'<div class="fm-result">{paragraphs}</div>', unsafe_allow_html=True)
            st.write("")
            g0, g1 = grade(result["source"]), grade(final)
            m1, m2, m3 = st.columns(3)
            m1.metric("Reading grade", f"{g1}", f"{g1 - g0:+.1f} from {g0}", delta_color="inverse",
                      help="Flesch-Kincaid US school grade. Lower is easier; 8 or below is "
                           "the target.")
            m2.metric("Faithfulness check", {"passed": "Passed", "fixed": "Passed after a fix"}
                      .get(report.get("status"), "Needs review"))
            m3.metric("Time", f"{result['seconds']:.0f} s")
            if report.get("summary"):
                st.caption(report["summary"])
            with st.expander("Copy the text"):
                st.code(final, language=None, wrap_lines=True)
            with st.expander("What each agent did"):
                atoms = loads(state.get("atoms"), [])
                rd = loads(state.get("readability_report"), {})
                defs = (state.get("definitions") or "").strip()
                st.markdown(f"**Extractor:** found {len(atoms)} medical facts.")
                st.markdown("**Simplifier:** " + (
                    "used no glossary definitions." if not defs or defs.startswith("No glossary")
                    else "used these MedlinePlus definitions:"))
                if defs and not defs.startswith("No glossary"):
                    st.text(defs[:1500])
                fixes = result.get("ran", {}).get("Refiner", 0)
                st.markdown("**Verifier:** " + ("the draft matched the source the first time."
                            if not fixes else f"flagged problems; the Refiner fixed the draft "
                                              f"({fixes} time(s))."))
                st.markdown(f"**Readability:** {rd.get('passes_used', 0)} rewrite pass(es)"
                            + (f", grade {rd['before']['fk_grade']:.1f} to "
                               f"{rd['after']['fk_grade']:.1f}"
                               if (rd.get("before") or {}).get("fk_grade") is not None
                               and (rd.get("after") or {}).get("fk_grade") is not None else "")
                            + ". Any pass that changed a number or dropped a 'not' was rejected.")
                st.markdown(f"**Final Check:** {report.get('summary', 'no report')}")
                for item in report.get("remaining", []):
                    st.markdown(f"- Still flagged: {item}")
