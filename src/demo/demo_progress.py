"""Which of the five demo steps is running, from the pipeline's agent events.

The pipeline has more agents than the demo shows. Each one belongs to one of the five
steps on screen (the Verifier's Refiner is part of "Verifier", the final fix loop is part
of "Final Check"). This module turns "agent X started / finished" into the state of each
step, and draws the timeline as HTML. It has no Streamlit or API code, so it is tested
offline (src/tests/test_demo_app.py).
"""
from __future__ import annotations

import html

ACCENT = "#2563EB"   # the site's blue (header logo, main button)

# Each step's own colour: light pastels in the same cool family as ACCENT
COLORS = {
    "extractor": "#A7F3E0",    # mint
    "simplifier": "#A5D8FF",   # sky
    "verifier": "#B4C6FC",     # cornflower
    "readability": "#C7BFFA",  # periwinkle
    "finalcheck": "#E0C3FC",   # lavender
}

# (key, label, what it does in one line)
STEPS = [
    ("extractor", "Extractor", "Pulls out every medical fact"),
    ("simplifier", "Simplifier", "Writes plain language, with glossary definitions"),
    ("verifier", "Verifier", "Checks the draft against the source"),
    ("readability", "Readability", "Shortens text toward grade&nbsp;8"),
    ("finalcheck", "Final Check", "Checks the final text again"),
]

# Every pipeline agent the demo shows -> (step, what to say while it runs)
AGENTS = {
    "Extractor": ("extractor", "Pulling out the medical facts"),
    "SentenceAtoms": ("extractor", "Splitting the text into sentences"),
    "Simplifier": ("simplifier", "Looking up definitions and writing a draft"),
    "DraftFromAtoms": ("simplifier", "Joining the facts"),
    "Verifier": ("verifier", "Checking the draft against the source"),
    "StopIfDraftFaithful": ("verifier", "Checking the draft against the source"),
    "Refiner": ("verifier", "Fixing what the check flagged"),
    "Readability": ("readability", "Shortening sentences"),
    "DraftIsFinal": ("readability", "Passing the draft on"),
    "FinalCheck": ("finalcheck", "Checking the final text"),
    "FinalGuard": ("finalcheck", "Checking numbers and negations"),
    "StopIfFaithful": ("finalcheck", "Checking the final text"),
    "FinalRefiner": ("finalcheck", "Fixing the final text"),
    "FinalRecheck": ("finalcheck", "Re-checking the fixed text"),
    "FinalRecheckGuard": ("finalcheck", "Checking numbers and negations"),
    "NeedsReviewFlag": ("finalcheck", "Writing the report"),
}
ORDER = [s[0] for s in STEPS]


def new_progress() -> dict:
    """{step: {"status": "waiting"|"running"|"done", "seconds": float, "doing": str}}"""
    return {k: {"status": "waiting", "seconds": 0.0, "doing": ""} for k in ORDER}


def apply_event(progress: dict, event: dict) -> dict:
    """Update the steps for one event: {"kind": "start"|"end"|"finished", "agent", "seconds"}.

    A step that starts marks every earlier step done (a loop can go back to an earlier
    agent, but on screen the pipeline only moves forward). "finished" marks all done.
    """
    kind = event.get("kind")
    if kind == "finished":
        for k in ORDER:
            p = progress[k]
            p["status"] = {"running": "done", "waiting": "skipped"}.get(p["status"], p["status"])
            p["doing"] = ""
        return progress
    if event.get("agent") not in AGENTS:
        return progress   # the pipeline itself and its loops: not a step on screen
    step, doing = AGENTS[event["agent"]]
    if kind == "start":
        for k in ORDER[:ORDER.index(step)]:
            p = progress[k]
            p["status"] = {"running": "done", "waiting": "skipped"}.get(p["status"], p["status"])
            p["doing"] = ""
        progress[step]["status"] = "running"
        progress[step]["doing"] = doing
    elif kind == "end":
        progress[step]["seconds"] = round(progress[step]["seconds"]
                                          + float(event.get("seconds") or 0), 1)
    return progress


CSS = """
<style>
.fm-timeline { padding: 6px 0 6px 2px; font-family: inherit; }
.fm-step { display: flex; align-items: flex-start; gap: 14px; position: relative; height: 92px; }
.fm-step:last-child { height: auto; }
.fm-step:not(:last-child)::after { content: ""; position: absolute; left: 17px; top: 40px; bottom: 4px;
  width: 2px; border-radius: 2px; background: #E2E8F0; }
.fm-step.done:not(:last-child)::after { background: var(--c); }
.fm-dot { flex: 0 0 36px; height: 36px; border-radius: 50%; box-sizing: border-box;
  display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 14px;
  background: #FFFFFF; border: 2px solid #CBD5E1; color: #64748B; transition: all .3s; }
.fm-step.running .fm-dot { background: var(--c); border-color: var(--c); color: #1E3A8A;
  animation: fm-glow 1.4s ease-in-out infinite; }
.fm-step.done .fm-dot { background: var(--c); border-color: var(--c); color: #1E3A8A; }
.fm-step.waiting .fm-dot { border-color: var(--c); }
.fm-step.skipped .fm-dot { opacity: .45; }
@keyframes fm-glow {
  0%, 100% { box-shadow: 0 0 0 0 var(--c); }
  50% { box-shadow: 0 0 0 8px transparent, 0 0 24px 8px var(--c); }
}
.fm-text { padding-top: 6px; }
.fm-name { font-weight: 600; font-size: 15px; color: #0F172A; letter-spacing: -0.1px; }
.fm-step.waiting .fm-name, .fm-step.skipped .fm-name { color: #94A3B8; }
.fm-sub { font-size: 13px; color: #64748B; margin-top: 2px; line-height: 1.4; }
.fm-step.running .fm-sub { color: #2563EB; font-weight: 500; }
</style>
"""


def timeline_html(progress: dict) -> str:
    """The five steps as HTML: numbered while waiting, glowing while running, ticked when done."""
    rows = []
    for n, (key, label, what) in enumerate(STEPS, 1):
        p = progress[key]
        status = p["status"]
        mark = "&#10003;" if status == "done" else str(n)
        if status == "running":
            sub = html.escape(p["doing"] or what) + "&hellip;"
        elif status == "done":
            sub = (f"Done in {p['seconds']:.0f} s" if p["seconds"] >= 1
                   else "Done in under 1 s" if p["seconds"] else "Done")
        elif status == "skipped":
            sub = "Not needed this time"
        else:
            sub = what   # our own fixed text; may hold &nbsp;
        rows.append(f'<div class="fm-step {status}" style="--c:{COLORS[key]}">'
                    f'<div class="fm-dot">{mark}</div>'
                    f'<div class="fm-text"><div class="fm-name">{html.escape(label)}</div>'
                    f'<div class="fm-sub">{sub}</div></div></div>')
    return CSS + '<div class="fm-timeline">' + "".join(rows) + "</div>"
