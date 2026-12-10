"""FaithfulMed clinic demo: the pipeline as a doctor and a patient would use it.

    python src/demo/clinic/server.py          # from the repo root; the key comes from .env
    open http://127.0.0.1:8100                # live runs
    open http://127.0.0.1:8100/?replay        # replays a saved real run where one exists

Three views on one page:
  Clinician  today's synthetic patients; write a patient explanation and watch the agents
             run (streamed with Server-Sent Events); review the draft next to the note,
             with each sentence linked to its source and possible problems flagged; edit,
             remove or mark flagged sentences reviewed (every edit is re-checked by the
             plain-code guards); approve and send.
  Patient    a phone showing the patient portal: MedlinePlus definitions for medical words,
             the doctor's original line for any sentence, and questions back to the doctor.
  Behind the scenes   the pipeline diagram, a step-by-step trace of the last run, stress
             tests that break the text on purpose, and the leaderboard results.

The pipeline is notebooks/adk_pipeline.py, the same one src/demo/app.py and the leaderboard
use. Settings (environment variables): FM_MODEL (default: the pipeline's DEFAULT_MODEL),
FM_RAG (default "exact" if the MedlinePlus index in chroma/ exists, else "off"),
FM_PORT (default 8100), FM_FORCE_IPV4=1 (only for networks where IPv6 to Google hangs).
"""
import asyncio
import hashlib
import json
import os
import re
import socket
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for sub in ("notebooks", "src", "src/agents", "src/eval", "src/demo"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))
RESULTS = HERE / "leaderboard_results.json"
FEEDBACK = HERE / "feedback.jsonl"

if os.environ.get("FM_FORCE_IPV4") == "1":
    _orig_getaddrinfo = socket.getaddrinfo
    socket.getaddrinfo = lambda *a, **k: (
        [r for r in _orig_getaddrinfo(*a, **k) if r[0] == socket.AF_INET] or _orig_getaddrinfo(*a, **k))

import run_batch as RB  # noqa: E402

RB.load_env()   # same .env loading as the leaderboard and the Streamlit demo

# Count Gemini HTTP calls, so the page can show how many each run makes.
import aiohttp  # noqa: E402
import httpx  # noqa: E402

CALLS = {"n": 0}
_areq = aiohttp.ClientSession._request


async def _acount(self, *a, **k):
    CALLS["n"] += 1
    return await _areq(self, *a, **k)


aiohttp.ClientSession._request = _acount
_send = httpx.Client.send


def _scount(self, *a, **k):
    CALLS["n"] += 1
    return _send(self, *a, **k)


httpx.Client.send = _scount

import textstat  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse  # noqa: E402
from google.adk.plugins.base_plugin import BasePlugin  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

import adk_pipeline as P  # noqa: E402
import final_check_agent as FC  # noqa: E402

MODEL = os.environ.get("FM_MODEL", P.DEFAULT_MODEL)
RAG = os.environ.get("FM_RAG") or ("exact" if (REPO / "chroma").exists() else "off")
_AGENTS: dict = {}
_CLIENT = None


def get_agent(kind: str):
    """One pipeline per source kind, built on first use (a replay never needs one)."""
    if kind not in _AGENTS:
        _AGENTS[kind] = P.build_pipeline(model=MODEL, rag_mode=RAG, source_kind=kind)
    return _AGENTS[kind]


def client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(http_options=types.HttpOptions(timeout=90_000))
    return _CLIENT


# ------------------------------------------------------------------ samples
# Synthetic patients for the clinic demo. Names are made up; no real people or data.
SAMPLES = [
    {"id": "discharge", "title": "Discharge summary", "tag": "pneumonia",
     "name": "Maria Alvarez", "age": 62, "sex": "F", "reason": "Pneumonia", "unit": "Inpatient medicine",
     "kind": "record", "text": (REPO / "src/demo/sample_note.txt").read_text().strip()},
    {"id": "clinic", "title": "Clinic visit", "tag": "diabetes",
     "name": "Robert Chen", "age": 58, "sex": "M", "reason": "Diabetes follow-up", "unit": "Primary care", "kind": "record",
     "text": ("CLINIC VISIT NOTE\n\nPatient is a 58-year-old male with hypertension and type 2 "
              "diabetes, seen for follow-up.\n\nLABS: HbA1c 8.2%, up from 7.4% three months ago. "
              "LDL 142 mg/dL. Kidney function normal.\n\nASSESSMENT: Diabetes not at goal. "
              "Denies chest pain. No numbness in the feet.\n\nPLAN:\n1. Start metformin 500 mg "
              "twice daily with meals.\n2. Continue lisinopril 20 mg once daily.\n3. Possible "
              "statin, to be discussed at next visit.\nFollow up in 3 months with repeat HbA1c.")},
    {"id": "radiology", "title": "CT report", "tag": "kidney stone",
     "name": "Dana Brooks", "age": 41, "sex": "F", "reason": "Left side pain", "unit": "Emergency department", "kind": "record",
     "text": ("CT ABDOMEN AND PELVIS WITHOUT CONTRAST\n\nINDICATION: Left flank pain for 2 days.\n\n"
              "FINDINGS: 5 mm stone in the lower pole of the left kidney. No hydronephrosis. "
              "No stone in the ureters. Appendix is normal. No free fluid.\n\nIMPRESSION: "
              "1. Small non-obstructing left kidney stone, likely the cause of pain.\n2. No other "
              "acute findings.\n\nRECOMMENDATION: Drink at least 2 liters of water daily. "
              "Follow-up ultrasound in 6 months.")},
    {"id": "medaesqa", "title": "Reply to a patient question", "tag": "MedAESQA #116",
     "name": "James Walker", "age": 49, "sex": "M", "reason": "Sleep apnea question", "unit": "Sleep clinic",
     "question": "Can I treat my sleep apnea without a machine?", "kind": "general",
     "text": ("There are ways to prevent and treat sleep apnea naturally. Lifestyle changes may "
              "prevent and treat sleep apnea. Sleep apnea can be prevented by losing weight and "
              "keeping it down with diet and exercise; quitting alcohol and smoking; and changing "
              "sleep position. While Continuous Positive Airway Pressure (CPAP, a machine that "
              "uses mild air pressure to keep breathing airways open while you sleep) is the "
              "standard treatment for obstructive sleep apnea (OSA), Chinese massage Tui Na, "
              "dental treatments to change teeth and jaw position; and exercises for tongue and "
              "throat reduce snoring and apnea. Treatments with drugs, nerve stimulation and "
              "surgery were also suggested.")},
]

GEN_PROMPT = """Write a realistic but completely made-up {kind} for a fictional adult patient.
Rules:
- 120 to 170 words, plain text, standard clinical section headings in capitals and common
  clinical abbreviations.
- Include 4 to 6 specific numbers (medication doses, lab values, durations in days or weeks).
- Include at least two negated findings (for example "No fever." or "Denies chest pain.").
- Include one uncertain finding (for example "Possible ..." or "to be evaluated").
- Include at least one medication with dose and frequency, and one follow-up instruction.
- No names, no dates, no hospital names, no identifiers of any kind.
Return only the note text."""

# ------------------------------------------------------------------ step notes / details
NODE = {"Extractor": "extract", "Simplifier": "simplify", "Verifier": "verify",
        "Refiner": "refine", "Readability": "readability", "FinalCheck": "finalcheck",
        "FinalGuard": "guards", "FinalRefiner": "fix", "FinalRecheck": "fix",
        "FinalRecheckGuard": "fix", "NeedsReviewFlag": "report"}
GLOSS = re.compile(r'matched "([^"]+)" \| title "([^"]+)"')
GLOSS_DEF = re.compile(r'matched "([^"]+)" \| title "([^"]+)"(?:[ \t]*\n[ \t]*definition:[ \t]*([^\n]*))?')


def short_def(text: str, limit: int = 340) -> str:
    """First two sentences of a MedlinePlus definition, for a patient-sized popup."""
    text = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", text or "")).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = " ".join(parts[:2])
    return out if len(out) <= limit else out[:limit].rsplit(" ", 1)[0] + " ..."


def _jl(raw, default):
    try:
        return json.loads(raw) if isinstance(raw, str) else (raw if raw is not None else default)
    except (TypeError, json.JSONDecodeError):
        return default


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _words(text) -> int:
    return len((text or "").split())


def step_note(name: str, st) -> tuple[str, str]:
    if name == "Extractor":
        return "ok", f"{len(P.parse_atoms(st.get('atoms')))} facts"
    if name == "Simplifier":
        return "ok", f"draft + {_plural(st.get('definitions', '').count('| EXACT |'), 'definition')}"
    if name == "Verifier":
        v = P.parse_verdict(st.get("verdict"))
        if v.get("faithful") is True:
            return "ok", "faithful"
        parts = [f"{len(v[k])} {lab}" for k, lab in (
            ("unsupported_claims", "unsupported"), ("omissions", "missing"),
            ("negation_errors", "negation"), ("unexplained_terms", "unexplained")) if v.get(k)]
        return "flag", ", ".join(parts) or "not faithful"
    if name == "Refiner":
        return "ok", "rewrote the draft"
    if name == "Readability":
        r = _jl(st.get("readability_report"), {})
        before, after = (r.get("before") or {}).get("fk_grade"), (r.get("after") or {}).get("fk_grade")
        if r.get("passes_used"):
            return "ok", f"grade {before:.1f} to {after:.1f}"
        return "ok", f"grade {after:.1f}, no rewrite" if after is not None else "done"
    if name in ("FinalGuard", "FinalRecheckGuard"):
        v = _jl(st.get("final_verdict"), {})
        return ("ok", "all match") if v.get("faithful") is True else ("flag", "problems found")
    if name == "FinalCheck":
        return "ok", "checked"
    if name in ("FinalRefiner", "FinalRecheck"):
        return "ok", "fixing"
    if name == "NeedsReviewFlag":
        rep = _jl(st.get("faithfulness_report"), {})
        return ("ok" if rep.get("status") in ("passed", "fixed") else "flag"), rep.get("status", "done")
    return "ok", ""


def step_detail(name: str, st) -> dict:
    if name == "Extractor":
        xr = _jl(st.get("extractor_report"), {})
        atoms = [{k: a.get(k) for k in ("id", "type", "text", "assertion", "subject")}
                 for a in P.parse_atoms(st.get("atoms"))]
        return {"kind": "facts", "atoms": atoms, "rejected": len(xr.get("rejected") or []),
                "raw": st.get("atoms", "")}
    if name == "Simplifier":
        return {"kind": "simplify",
                "glossary": [{"term": t.strip(), "title": ti} for ts, ti in GLOSS.findall(st.get("definitions", ""))
                             for t in ts.split(";") if t.strip()],
                "unexplained": _jl(st.get("unexplained_terms"), []), "words": _words(st.get("draft")),
                "raw": st.get("simplifier_report", "")}
    if name in ("Verifier", "FinalCheck", "FinalRecheck"):
        key = "verdict" if name == "Verifier" else "final_verdict"
        return {"kind": "verdict", "verdict": P.parse_verdict(st.get(key)), "raw": st.get(key, "")}
    if name in ("FinalGuard", "FinalRecheckGuard"):
        return {"kind": "verdict", "guards": True, "verdict": _jl(st.get("final_verdict"), {}),
                "raw": st.get("final_verdict", "")}
    if name in ("Refiner", "FinalRefiner"):
        text = st.get("draft" if name == "Refiner" else "final", "")
        return {"kind": "text", "text": text, "words": _words(text), "raw": text}
    if name == "Readability":
        return {"kind": "readability", "report": _jl(st.get("readability_report"), {}),
                "raw": st.get("readability_report", "")}
    if name == "NeedsReviewFlag":
        return {"kind": "report", "report": _jl(st.get("faithfulness_report"), {}),
                "raw": st.get("faithfulness_report", "")}
    return {"kind": "none", "raw": ""}


class Live(BasePlugin):
    def __init__(self, queue: asyncio.Queue, t0: float):
        super().__init__(name="live")
        self.q, self.t0, self.rounds, self.calls_at, self.calls0 = queue, t0, {}, {}, CALLS["n"]
        self.timeline = []

    def _base(self, name):
        return {"agent": name, "node": NODE[name], "t": round(time.time() - self.t0, 2),
                "calls": CALLS["n"] - self.calls0, "id": f"{name}-{self.rounds.get(name, 1)}"}

    async def before_agent_callback(self, *, agent, callback_context):
        if agent.name in NODE:
            self.rounds[agent.name] = self.rounds.get(agent.name, 0) + 1
            self.calls_at[agent.name] = CALLS["n"]
            await self.q.put({"type": "step", "phase": "start", "round": self.rounds[agent.name],
                              **self._base(agent.name)})
        return None

    async def after_agent_callback(self, *, agent, callback_context):
        if agent.name in NODE:
            st = callback_context.state
            status, note = step_note(agent.name, st)
            detail = step_detail(agent.name, st)
            if isinstance(detail.get("raw"), str) and len(detail["raw"]) > 6000:
                detail["raw"] = detail["raw"][:6000] + " ..."
            ev = {"type": "step", "phase": "end", "status": status, "note": note,
                  "round": self.rounds.get(agent.name, 1),
                  "step_calls": CALLS["n"] - self.calls_at.get(agent.name, CALLS["n"]),
                  "model": MODEL, "detail": detail, **self._base(agent.name)}
            self.timeline.append({k: ev[k] for k in ("agent", "round", "t", "status", "note", "step_calls")})
            await self.q.put(ev)
        return None


# ------------------------------------------------------------------ text analysis
NUM = re.compile(r"(?<![A-Za-z\d.^])(?!\d+\.\s)\d+(?:\.\d+)?(?:/\d+)?"
                 r"(?:\s?x10\^\d+/L|\s?mg(?:/dL)?|\s?mm|\s?liters?|%)?(?![A-Za-z\d])")
CORE = re.compile(r"\d+(?:\.\d+)?")
NEG_SRC = re.compile(r"\b(?:no|denies|do not|without|not)\b(?:\s+[a-z-]+){1,2}", re.I)
NEG_OUT = re.compile(r"\b(?:do not|does not|did not|not|no|never|without)\b"
                     r"(?:\s+(?:have|has|had|a|an|any))*(?:\s+[a-z-]+){1,2}", re.I)
SENT = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")
HEDGE = re.compile(r"\b(may|might|possibl[ey]|likely|probabl[ey]|consistent with|could|suspected|"
                   r"suggest(?:s|ive)?|perhaps)\b", re.I)
PAST = re.compile(r"\b(you had|you've had|was done|were done|was performed|were performed|"
                  r"you completed|you already had)\b", re.I)
FUTURE = re.compile(r"\b(to be|will|scheduled|planned|follow[- ]?up|in \d+ (?:days?|weeks?|months?))\b", re.I)
STOP = set("a an the of and or to in on for with is are was were be you your has have had this "
           "that it at by as from not no do does which who also can".split())


def cores(text: str) -> set[str]:
    return {CORE.match(m.group()).group() for m in NUM.finditer(text)}


def toks(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


END = re.compile(r"[.!?]+(?=\s|$)|\n+")  # a period inside "13.2" or "7.9%" is not an end


def split_sents(text: str) -> list[tuple[int, int]]:
    out, start = [], 0
    ends = [m.end() for m in END.finditer(text)]
    if not ends or ends[-1] < len(text):
        ends.append(len(text))
    for e in ends:
        a, b = start, e
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1] == "\n":
            b -= 1
        if b > a:
            out.append((a, b))
        start = e
    return out


def segments(text: str, spans, lo=0, hi=None) -> list[dict]:
    hi = len(text) if hi is None else hi
    spans = sorted((max(a, lo), min(b, hi), c, t) for a, b, c, t in spans if a < hi and b > lo)
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, pos = [], lo
    for a, b, cls, title in spans:
        if a < pos:
            continue
        if a > pos:
            out.append({"t": text[pos:a]})
        out.append({"t": text[a:b], "c": cls, "title": title})
        pos = b
    if pos < hi:
        out.append({"t": text[pos:hi]})
    return out


def text_spans(source: str, final: str, definitions: str):
    src_cores = cores(source)
    spans = []
    for m in NUM.finditer(final):
        core = CORE.match(m.group()).group()
        spans.append((m.start(), m.end(), "num" if core in src_cores else "num new",
                      "" if core in src_cores else "Not in the note"))
    spans += [(m.start(), m.end(), "neg", "") for m in NEG_OUT.finditer(final)]
    glossary = []
    for terms, title, definition in GLOSS_DEF.findall(definitions or ""):
        for term in (t.strip() for t in terms.split(";")):
            if term:
                glossary.append({"term": term, "title": title, "definition": short_def(definition)})
        m = re.search(re.escape(term), final, re.I)
        if m:
            spans.append((m.start(), m.end(), "gloss", f"MedlinePlus: {title}"))
    return spans, glossary


def sentence_review(source: str, atoms: list[dict], final: str, spans) -> list[dict]:
    """Per sentence: segments, best-matching sentence in the note, and possible-issue flags."""
    # Section headings ("PAST MEDICAL HISTORY:") are not content; drop them before matching.
    header = re.compile(r"^(?:[A-Z][A-Z0-9 /&()'\-]{2,60}:\s*)+")
    src_sents = [header.sub("", source[a:b].strip()) for a, b in split_sents(source) if b - a > 3]
    src_sents = [s for s in src_sents if len(s) > 3]
    src_cores = cores(source)
    out = []
    bounds = split_sents(final)
    for i, (a, b) in enumerate(bounds):
        s = final[a:b]
        ts = toks(s)
        best, score = "", 0.0
        for cand in src_sents:
            tc = toks(cand)
            if ts and tc:
                both = len(ts & tc)
                # half word overlap, half "how much of the note line is covered", so a short
                # line like "Hypertension." wins when the sentence fully covers it
                sc = 0.5 * both / ((len(ts) * len(tc)) ** 0.5) + 0.5 * both / len(tc) + 0.04 * both
                if sc > score:
                    best, score = cand, sc
        flags = []
        new_nums = sorted(cores(s) - src_cores)
        if new_nums:
            flags.append({"kind": "number", "msg": "Number not in the note: " + ", ".join(new_nums)
                          + ". It may come from a definition; a person should check it."})
        if PAST.search(s) and FUTURE.search(best):
            flags.append({"kind": "timing", "msg": "The note says this is planned, but this sentence says it already happened."})
        out.append({"i": i, "segments": segments(final, spans, a, b), "text": s,
                    "source": best if score >= 0.2 else "", "score": round(score, 2), "flags": flags})
    # Certainty: a diagnosis the note states as fact should not only appear hedged, and an
    # uncertain one should not be stated as fact. A hedge only counts if it comes just
    # before the term ("consistent with pneumonia" hedges pneumonia, not the infiltrate
    # named earlier in the same sentence).
    def hedges(term: str, sent: str) -> bool:
        i = sent.lower().find(term)
        return i >= 0 and bool(HEDGE.search(sent[max(0, i - 45):i]))

    for at in atoms:
        term = (at.get("term") or "").strip().lower()
        if len(term) < 4:
            continue
        hits = [o for o in out if term in o["text"].lower()]
        if not hits:
            continue
        hedged = [hedges(term, o["text"]) for o in hits]
        if at.get("assertion") == "present" and at.get("type") == "diagnosis" and all(hedged):
            for o in hits:
                o["flags"].append({"kind": "certainty", "msg": f"The note states “{at.get('term')}” as a diagnosis, but here it only appears with words like “may” or “consistent with”."})
        if at.get("assertion") == "uncertain" and not any(hedged):
            for o in hits:
                o["flags"].append({"kind": "certainty", "msg": f"The note says “{at.get('term')}” is only possible, but this sentence states it as certain."})
    return out


def analyze(source: str, st) -> dict:
    final = st.get("final", "") or ""
    atoms = P.parse_atoms(st.get("atoms"))
    verdict = _jl(st.get("final_verdict"), {})
    report = _jl(st.get("faithfulness_report"), {})
    src_cores, out_cores = cores(source), cores(final)
    s_spans = [(m.start(), m.end(), "num", "") for m in NUM.finditer(source)]
    s_spans += [(m.start(), m.end(), "neg", "") for m in NEG_SRC.finditer(source)]
    o_spans, glossary = text_spans(source, final, st.get("definitions", ""))
    sentences = sentence_review(source, atoms, final, o_spans)
    negated = [a for a in atoms if a.get("assertion") == "negated"]
    neg_errors = verdict.get("negation_errors") or []
    return {
        "source_segments": segments(source, s_spans),
        "sentences": sentences,
        "source_grade": round(textstat.flesch_kincaid_grade(source), 1),
        "final_grade": round(textstat.flesch_kincaid_grade(final), 1) if final else None,
        "n_atoms": len(atoms),
        "numbers": {"kept": len(src_cores & out_cores), "total": len(src_cores),
                    "added": sorted(out_cores - src_cores), "missing": sorted(src_cores - out_cores)},
        "negations": {"kept": max(len(negated) - len(neg_errors), 0), "total": len(negated)},
        "glossary": glossary,
        "n_flags": sum(len(s["flags"]) for s in sentences),
        "status": report.get("status"), "summary": report.get("summary"),
        "needs_review": st.get("needs_review"),
        "terms_not_explained": report.get("terms_not_explained") or [],
    }


# ------------------------------------------------------------------ stress tests
FAIL_KEYS = ("unsupported_claims", "omissions", "negation_errors")


def mutate(final: str, kind: str):
    """Break the patient text on purpose. Returns (new_text, (start, end) of the change, what)."""
    if kind == "dose":
        m = re.search(r"\b(\d+)(\s?mg)\b", final)
        if m:
            n = int(m.group(1))
            new = str(n // 10 if n >= 20 else n * 10)
            return (final[:m.start(1)] + new + final[m.end(1):], (m.start(1), m.start(1) + len(new) + len(m.group(2))),
                    f"Changed the dose “{m.group(0)}” to “{new}{m.group(2)}”")
        m = re.search(r"\b\d+(?:\.\d+)?\b", final)
        if m:
            new = str(int(float(m.group()) * 2) + 1)
            return final[:m.start()] + new + final[m.end():], (m.start(), m.start() + len(new)), f"Changed “{m.group()}” to “{new}”"
    if kind == "negation":
        m = re.search(r"\b(?:do|does|did) not\s+", final, re.I) or re.search(r"\bnot\s+", final, re.I)
        if m:
            nxt = re.match(r"[\w-]+(?:\s+[\w-]+){0,3}", final[m.end():])
            span_end = m.start() + (len(nxt.group()) if nxt else 0)
            return (final[:m.start()] + final[m.end():], (m.start(), span_end),
                    f"Removed “{m.group().strip()}”, so a “no” became a “yes”")
    if kind == "add":
        add = " You should also take aspirin 81 mg every day."
        bounds = split_sents(final)
        cut = bounds[0][1] if bounds else len(final)
        return (final[:cut] + add + final[cut:], (cut + 1, cut + len(add)),
                "Added a medication the note never mentions (aspirin 81 mg)")
    if kind == "drop":
        for a, b in split_sents(final):
            if re.search(r"\d+\s?mg", final[a:b]):
                gone = final[a:b].strip()
                return final[:a] + final[b:].lstrip(), None, f"Deleted the sentence “{gone}”"
    return None


def judge(source, atoms_raw, definitions, text):
    """One Gemini call with the pipeline's own FinalCheck prompt."""
    prompt = P._verifier_instruction("final")
    for k, v in (("source", source), ("atoms", atoms_raw), ("definitions", definitions), ("final", text)):
        prompt = prompt.replace("{" + k + "}", v or "")
    try:
        r = client().models.generate_content(model=MODEL, contents=prompt,
                                           config=types.GenerateContentConfig(temperature=0.0))
        return FC.parse_verdict(r.text), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:160]}"


# ------------------------------------------------------------------ recordings (for a steady demo video)
# Every live run is saved. A replay streams a saved real run with its real events, so a recorded
# demo shows the same catches on every take. The page labels replays as replays.
REC_DIR = HERE / "recordings"
REC_DIR.mkdir(exist_ok=True)
REPLAY_SECONDS = 15.0  # a replay never takes longer than this; shorter runs play at real speed


def note_key(note: str) -> str:
    return hashlib.sha256(note.strip().encode()).hexdigest()[:12]


def recording_for(note: str):
    k = note_key(note)
    pinned = REC_DIR / f"pinned-{k}.json"
    if pinned.exists():
        return pinned
    runs = sorted(REC_DIR.glob(f"run-{k}-*.json"))
    return runs[-1] if runs else None


class RecQueue(asyncio.Queue):
    """A queue that also keeps every event, so the run can be saved and replayed."""

    def __init__(self):
        super().__init__()
        self.log = []

    async def put(self, item):
        self.log.append(item)
        await super().put(item)


# ------------------------------------------------------------------ app
app = FastAPI()
JOBS: dict[str, asyncio.Queue] = {}
RUNS: dict[str, dict] = {}


async def replay_job(job_id: str, path: Path):
    q, t0 = JOBS[job_id], time.time()
    try:
        rec = json.loads(path.read_text())
        events = [e for e in rec["events"] if e.get("type") in ("step", "result")]
        span = max((e.get("t", 0) for e in events), default=1.0) or 1.0
        scale = min(1.0, REPLAY_SECONDS / span)
        RUNS[job_id] = {**rec["run"], "replay_of": rec["run"].get("at")}
        prev = 0.0
        for e in events:
            t = e.get("t", prev)
            await asyncio.sleep(max(0.0, (t - prev) * scale))
            prev = t
            e = {**e, "t": round(t * scale, 2), "replay": True}
            if e["type"] == "result":
                e.update(run_id=job_id, recorded_t=rec["run"].get("elapsed_s"), recorded_at=rec["run"].get("at"))
            await q.put(e)
    except Exception as e:  # noqa: BLE001
        await q.put({"type": "error", "message": f"replay failed: {type(e).__name__}: {str(e)[:200]}"})
    await q.put({"type": "done"})


async def run_job(job_id: str, note: str, kind: str = "record"):
    q, t0 = JOBS[job_id], time.time()
    plugin = Live(q, t0)
    try:
        runner = InMemoryRunner(agent=get_agent(kind), app_name="faithfulmed", plugins=[plugin])
        session = await runner.session_service.create_session(
            app_name="faithfulmed", user_id="demo", state=P.new_session_state(note))
        async for _ in runner.run_async(
                user_id="demo", session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        st = dict((await runner.session_service.get_session(
            app_name="faithfulmed", user_id="demo", session_id=session.id)).state)
        result = analyze(note, st)
        RUNS[job_id] = {"source": note, "state": st, "result": result, "timeline": plugin.timeline,
                        "elapsed_s": round(time.time() - t0, 1), "calls": CALLS["n"] - plugin.calls0,
                        "model": MODEL, "rag": RAG, "kind": kind, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        await q.put({"type": "result", "run_id": job_id, "t": round(time.time() - t0, 1),
                     "calls": CALLS["n"] - plugin.calls0, **result})
        try:
            rec = {"note_key": note_key(note), "events": q.log, "run": RUNS[job_id]}
            (REC_DIR / f"run-{note_key(note)}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
                json.dumps(rec, default=str))
        except Exception as e:  # noqa: BLE001
            print("could not save the recording:", e, flush=True)
    except Exception as e:  # noqa: BLE001
        await q.put({"type": "error", "message": f"{type(e).__name__}: {str(e)[:300]}"})
    await q.put({"type": "done"})


@app.get("/", response_class=HTMLResponse)
async def index():
    return (HERE / "index.html").read_text()


@app.get("/api/info")
async def info():
    return {"model": MODEL, "rag": RAG}


@app.get("/api/samples")
async def samples():
    return [{**s, "replay": recording_for(s["text"]) is not None} for s in SAMPLES]


@app.post("/api/generate")
async def generate(body: dict):
    kind = (body.get("kind") or "hospital discharge summary").strip()[:80]
    t = time.time()
    try:
        r = await asyncio.to_thread(client().models.generate_content, model=MODEL,
                                    contents=GEN_PROMPT.format(kind=kind),
                                    config=types.GenerateContentConfig(temperature=0.9))
        text = (r.text or "").strip().strip("`").strip()
        return {"text": text, "seconds": round(time.time() - t, 1), "model": MODEL}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"{type(e).__name__}: {str(e)[:200]}"}, status_code=502)


@app.post("/api/run")
async def run(body: dict):
    note = (body.get("note") or "").strip()
    if not note:
        return JSONResponse({"error": "The note is empty."}, status_code=400)
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = RecQueue()
    rec = recording_for(note) if body.get("mode") == "replay" else None
    if rec:
        asyncio.create_task(replay_job(job_id, rec))
        return {"id": job_id, "mode": "replay"}
    kind = body.get("kind") if body.get("kind") in ("record", "general") else "record"
    asyncio.create_task(run_job(job_id, note, kind))
    return {"id": job_id, "mode": "live"}


@app.get("/api/stream/{job_id}")
async def stream(job_id: str):
    q = JOBS.get(job_id)
    if q is None:
        return JSONResponse({"error": "unknown run"}, status_code=404)

    async def events():
        while True:
            ev = await q.get()
            yield f"data: {json.dumps(ev)}\n\n"
            if ev["type"] == "done":
                JOBS.pop(job_id, None)
                break

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/stress")
async def stress(body: dict):
    run_ = RUNS.get(body.get("run_id", ""))
    if not run_:
        return JSONResponse({"error": "Run the pipeline first."}, status_code=400)
    st, source = run_["state"], run_["source"]
    final = st.get("final", "")
    mut = mutate(final, body.get("kind", ""))
    if not mut:
        return JSONResponse({"error": "Nothing in this text to change for that test."}, status_code=400)
    text, span, what = mut
    atoms = P.parse_atoms(st.get("atoms"))
    guards = FC.deterministic_check(source, atoms, text)
    jv, jerr = (None, None)
    if body.get("judge", True):
        jv, jerr = await asyncio.to_thread(judge, source, st.get("atoms", ""), st.get("definitions", ""), text)
    merged = FC.merge(jv, guards)
    spans = [(span[0], span[1], "changed", "changed on purpose")] if span else []
    return {"what": what, "segments": segments(text, spans),
            "guards": {k: guards.get(k, []) for k in FAIL_KEYS},
            "guards_caught": any(guards.get(k) for k in FAIL_KEYS),
            "judge": {k: (jv or {}).get(k, []) for k in FAIL_KEYS} if jv else None,
            "judge_caught": (jv is not None and jv.get("faithful") is not True),
            "judge_error": jerr, "final_status": "faithful" if merged.get("faithful") else "sent for human review"}


@app.post("/api/check")
async def check(body: dict):
    """Re-check a clinician-edited explanation with the plain-code guards (no AI, instant)."""
    run_ = RUNS.get(body.get("run_id", ""))
    if not run_:
        return JSONResponse({"error": "Run the pipeline first."}, status_code=400)
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "The explanation is empty."}, status_code=400)
    st, source = run_["state"], run_["source"]
    guards = FC.deterministic_check(source, P.parse_atoms(st.get("atoms")), text)
    ok = not any(guards.get(k) for k in FAIL_KEYS)
    st2 = dict(st, final=text, final_verdict=json.dumps(guards),
               faithfulness_report=json.dumps({"status": "passed" if ok else "needs_review",
                                               "summary": "Re-checked by the safety guards after a clinician edit."}))
    result = analyze(source, st2)
    run_["edited"] = text
    return {**result, "guards": {k: guards.get(k, []) for k in FAIL_KEYS}, "ok": ok}


@app.post("/api/send")
async def send(body: dict):
    """Record the clinician's approval. The demo's patient portal shows what was approved."""
    run_ = RUNS.get(body.get("run_id", ""))
    if not run_:
        return JSONResponse({"error": "unknown run"}, status_code=404)
    run_["sent"] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "text": (body.get("text") or run_["state"].get("final", ""))[:20000],
                    "approved_by": (body.get("clinician") or "")[:80],
                    "flags_reviewed": [str(x)[:600] for x in (body.get("reviewed") or [])][:50],
                    "edited": bool(run_.get("edited"))}
    return {"ok": True, "at": run_["sent"]["at"]}


@app.post("/api/feedback")
async def feedback(body: dict):
    row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": body.get("run_id"),
           "who": (body.get("who") or "clinician")[:20],
           "sentence": (body.get("sentence") or "")[:600], "reason": (body.get("reason") or "")[:60],
           "comment": (body.get("comment") or "")[:600]}
    with FEEDBACK.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return {"ok": True, "count": sum(1 for _ in FEEDBACK.open())}


@app.get("/api/feedback")
async def feedback_list(run_id: str = ""):
    if not FEEDBACK.exists():
        return []
    rows = [json.loads(l) for l in FEEDBACK.read_text().splitlines() if l.strip()]
    return [r for r in rows if not run_id or r.get("run_id") == run_id]


@app.get("/api/report/{run_id}")
async def report(run_id: str):
    run_ = RUNS.get(run_id)
    if not run_:
        return JSONResponse({"error": "unknown run"}, status_code=404)
    st = run_["state"]
    fb = [json.loads(l) for l in FEEDBACK.read_text().splitlines()] if FEEDBACK.exists() else []
    body = {
        "faithfulmed_report": 1, "run_id": run_id, "created": run_["at"], "model": run_["model"],
        "glossary": run_["rag"], "elapsed_s": run_["elapsed_s"], "gemini_calls": run_["calls"],
        "source_note": run_["source"], "patient_text": st.get("final", ""),
        "status": run_["result"]["status"], "needs_review": run_["result"]["needs_review"],
        "faithfulness_report": _jl(st.get("faithfulness_report"), {}),
        "checks": {"numbers": run_["result"]["numbers"], "negations": run_["result"]["negations"],
                   "reading_grade": {"note": run_["result"]["source_grade"], "patient": run_["result"]["final_grade"]}},
        "facts": P.parse_atoms(st.get("atoms")),
        "glossary_used": run_["result"]["glossary"],
        "sentences": [{"text": s["text"], "from_note": s["source"], "flags": s["flags"]} for s in run_["result"]["sentences"]],
        "timeline": run_["timeline"],
        "clinician_edited_text": run_.get("edited"),
        "clinician_approval": run_.get("sent"),
        "messages": [r for r in fb if r.get("run_id") == run_id],
    }
    return JSONResponse(body, headers={"Content-Disposition": f'attachment; filename="faithfulmed_report_{run_id}.json"'})


@app.get("/api/benchmark")
async def benchmark():
    """The team leaderboard (notebooks/leaderboard.ipynb), saved as JSON for this page."""
    if not RESULTS.exists():
        return JSONResponse({"error": "no leaderboard results"}, status_code=404)
    return json.loads(RESULTS.read_text())


if __name__ == "__main__":
    port = int(os.environ.get("FM_PORT", "8100"))
    print(f"FaithfulMed demo: http://127.0.0.1:{port}  (model {MODEL}, glossary {RAG})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
