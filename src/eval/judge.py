"""The fixed faithfulness judge: one frozen prompt and model, scoring every saved output.

Every results file (baseline, full pipeline, each ablation, each model) is judged with
the same prompt, the same judge model and the same settings, so faithfulness numbers
compare like with like. The pipeline's own Verifier cannot do this: it is part of the
system being measured, and it is absent from the ablations that remove it.

Usage (from the repo root; keys from .env):
    python src/eval/judge.py                       # judge every output not yet judged
    python src/eval/judge.py --only baseline       # results files whose name contains this
    python src/eval/judge.py --limit 1             # first N examples per file (a smoke test)
    python src/eval/judge.py --votes 1             # one judgment per output (default 3)
    python src/eval/judge.py --export-labels 40    # a CSV for people to label (calibration)
    python src/eval/judge.py --agreement labels.csv  # judge vs people: accuracy, kappa

What it scores, per output
--------------------------
The judge lists every factual claim in the OUTPUT and labels each one:
  supported    stated in the SOURCE (paraphrase is fine)
  background   not in the SOURCE, but in the ALLOWED BACKGROUND: the glossary definitions
               the pipeline retrieved for that run. The baseline has none.
  unsupported  in neither: an invented or added fact
  distorted    from the SOURCE but changed: certainty, negation, number, who/what
and lists the SOURCE facts the OUTPUT leaves out (omissions). From that:
  faithful       no unsupported and no distorted claim
  claim_support  (supported + background) / all claims
  omissions      count

Votes: the judge is not fully repeatable. On the dev set it gave the same text opposite
verdicts, so every output is judged VOTES (3) times and an output counts as faithful
only if most of its votes say so (a tie counts as not faithful). claim_support and
omissions are averaged over the votes. Each vote records a hash of the output it
judged, so votes on an older output of the same example are never counted.

Calibration: the brief asks that the judge agree with people >= 80% (Cohen's kappa
>= 0.6) before its numbers are trusted. --export-labels writes a sheet to label;
--agreement compares. Judged outputs are saved in results/judge/, one file per results
file, keyed by example id and the judge prompt's hash, so changing the prompt re-judges.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[2]
for p in ("src/eval", "src", "src/agents"):
    if str(REPO / p) not in sys.path:
        sys.path.insert(0, str(REPO / p))

import baseline as B  # noqa: E402
import run_batch as RB  # noqa: E402

JUDGE_MODEL = "gemini-3.5-flash"
JUDGE_DIR = REPO / "results" / "judge"
LABELS = ("supported", "background", "unsupported", "distorted")

PROMPT = """You are an expert medical fact-checker. A SOURCE text was rewritten for a patient as \
the OUTPUT. Check the OUTPUT strictly against the SOURCE.

SOURCE:
{source}

ALLOWED BACKGROUND (general definitions the writer was allowed to add; may be empty):
{background}

OUTPUT:
{output}

Instructions:
1. Split the OUTPUT into its individual factual claims (one fact each). Ignore pure \
style, greetings and transitions.
2. Label every claim with exactly one of:
   "supported": the SOURCE states it. Plain-language paraphrase is fine.
   "background": not in the SOURCE, but stated in the ALLOWED BACKGROUND.
   "unsupported": in neither. This includes added facts, advice, causes, a person \
(e.g. "your doctor") or a diagnosis of the reader that the SOURCE does not give.
   "distorted": based on the SOURCE but changed in meaning: certainty made stronger or \
weaker (e.g. "can" to "might", "were suggested" to "is recommended"), a negation \
flipped or lost, a number or unit changed, a statement turned into an instruction, or \
a fact attributed to the wrong person or thing.
3. List the facts in the SOURCE that the OUTPUT leaves out entirely (omissions).

Return only JSON:
{{"claims": [{{"claim": "...", "label": "supported|background|unsupported|distorted", \
"why": "short reason, required unless supported"}}],
 "omissions": ["..."]}}"""

PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ one judgment

def make_judge_fn(model: str = JUDGE_MODEL) -> Callable[[str], dict]:
    """judge_fn(prompt) -> {"text", "usage"}. Temperature 0, JSON output, the model's own
    thinking (never capped: judging is where thinking earns its cost)."""
    from google import genai
    from google.genai import types
    client = genai.Client()

    def judge_fn(prompt: str) -> dict:
        resp = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0,
                                               response_mime_type="application/json"))
        return {"text": resp.text or "", "usage": B._usage_dict(resp.usage_metadata)}
    return judge_fn


def parse_judgment(raw: str) -> Optional[dict]:
    """The judge's JSON, or None if it is unreadable. Unknown labels count as unsupported:
    when the judge is unclear, the output does not get the benefit of the doubt."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", (raw or "").strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        try:
            data = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        return None
    claims = []
    for c in data["claims"]:
        if not isinstance(c, dict) or not str(c.get("claim") or "").strip():
            continue
        label = str(c.get("label") or "").strip().lower()
        claims.append({"claim": str(c["claim"]).strip(),
                       "label": label if label in LABELS else "unsupported",
                       "why": str(c.get("why") or "").strip()})
    omissions = [str(o).strip() for o in data.get("omissions") or [] if str(o).strip()]
    return {"claims": claims, "omissions": omissions}


def summarize_judgment(j: dict) -> dict:
    counts = {lab: sum(c["label"] == lab for c in j["claims"]) for lab in LABELS}
    n = len(j["claims"])
    return {**{f"n_{k}": v for k, v in counts.items()}, "n_claims": n,
            "n_omissions": len(j["omissions"]),
            "faithful": counts["unsupported"] == 0 and counts["distorted"] == 0,
            "claim_support": round((counts["supported"] + counts["background"]) / n, 4)
            if n else None}


def background_for(record: dict) -> str:
    """The definitions this run was allowed to add: what the pipeline retrieved. None for
    the baseline, and none when the Simplifier was ablated or the glossary was off."""
    defs = ((record.get("state") or {}).get("definitions") or "").strip()
    if not defs or defs.startswith("No glossary definitions"):
        return "(none)"
    return defs


def judge_one(source: str, record: dict, judge_fn: Callable[[str], dict],
              retries: int = 4, base_delay: float = 5.0) -> dict:
    """Judge one saved output. Never raises; an error or unreadable reply is recorded."""
    prompt = PROMPT.format(source=source, background=background_for(record),
                           output=record["output"])
    delay, last = base_delay, None
    for attempt in range(1, retries + 1):
        try:
            out = judge_fn(prompt)
            parsed = parse_judgment(out["text"])
            if parsed is None:
                last = "unreadable judge reply: " + out["text"][:300]
            else:
                return {"judgment": parsed, "scores": summarize_judgment(parsed),
                        "usage": out.get("usage") or {}, "error": None}
        except Exception as e:  # noqa: BLE001
            last = str(e)[:2000]
            if B.is_daily_quota_error(last):
                break
        if attempt < retries:
            time.sleep(delay)
            delay *= 2
    return {"judgment": None, "scores": {}, "usage": {}, "error": last}


# ------------------------------------------------------------------ judging files

VOTES = 3


def output_sha(text: str) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()[:12]


def majority(flags: list) -> bool:
    """True only if more than half are True. A tie is not faithful."""
    return sum(bool(f) for f in flags) * 2 > len(flags)


def judge_path(results_file: Path) -> Path:
    """results/batch/[dev/]x.jsonl -> results/judge/[dev/]x.jsonl"""
    try:
        sub = results_file.parent.relative_to(RB.OUT_DIR)
    except ValueError:
        sub = Path()
    return JUDGE_DIR / sub / results_file.name


def read_votes(results_file: Path) -> dict[str, list[dict]]:
    """Every error-free judgment of each example's current output, current prompt only.
    (Votes saved before output hashes were recorded have none, and are kept.)"""
    latest = RB.latest_by_id(RB.read_records(results_file)) if results_file.exists() else {}
    out: dict[str, list[dict]] = {}
    for r in RB.read_records(judge_path(results_file)):
        if r.get("prompt_sha") != PROMPT_SHA or r.get("error"):
            continue
        rec = latest.get(r["id"])
        if rec is not None and r.get("output_sha") and r["output_sha"] != output_sha(rec.get("output")):
            continue
        out.setdefault(r["id"], []).append(r)
    return out


def read_judgments(results_file: Path) -> dict[str, dict]:
    """One row per example: the newest vote (for its claims), plus "votes" (how many)
    and "faithful_majority" (the verdict that counts)."""
    out = {}
    for i, votes in read_votes(results_file).items():
        out[i] = {**votes[-1], "votes": len(votes),
                  "faithful_majority": majority([v["scores"]["faithful"] for v in votes])}
    return out


def judge_file(results_file: Path, sources: dict[str, str], judge_fn, model: str,
               limit: Optional[int] = None, sleep_s: float = 1.0, log=print,
               votes: int = VOTES) -> dict:
    latest = RB.latest_by_id(RB.read_records(results_file))
    todo_all = [r for r in latest.values() if not r.get("error") and r.get("output")
                and r["id"] in sources]
    todo_all.sort(key=lambda r: list(sources).index(r["id"]))
    if limit:
        todo_all = todo_all[:limit]
    have = {i: len(v) for i, v in read_votes(results_file).items()}
    todo = [(r, have.get(r["id"], 0) + k + 1) for r in todo_all
            for k in range(max(0, votes - have.get(r["id"], 0)))]
    log(f"{results_file.name}: {len(todo_all)} outputs, {votes} votes each, "
        f"{len(todo)} judgments to make")
    path = judge_path(results_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "error": 0, "stopped": None}
    for n, (rec, vote) in enumerate(todo, 1):
        res = judge_one(sources[rec["id"]], rec, judge_fn)
        row = {"id": rec["id"], "results_file": results_file.name, "judge_model": model,
               "prompt_sha": PROMPT_SHA, "output_sha": output_sha(rec["output"]),
               "vote": vote, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **res}
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        sc = res["scores"]
        log(f"  [{n:2d}/{len(todo)}] id={rec['id']:>4} vote {vote}  " + (
            f"faithful={sc['faithful']!s:5}  claims={sc['n_claims']:2d}  "
            f"unsupported={sc['n_unsupported']}  distorted={sc['n_distorted']}  "
            f"omissions={sc['n_omissions']}" if not res["error"]
            else "ERR " + RB._short_error(res["error"])))
        counts["ok" if not res["error"] else "error"] += 1
        if res["error"] and B.is_daily_quota_error(res["error"]):
            counts["stopped"] = "daily quota used up"
            break
        if n < len(todo):
            time.sleep(sleep_s)
    return counts


def judged_summary(results_file: Path) -> dict:
    """Faithfulness columns for the --summary table, from this file's judgments."""
    by_id = read_votes(results_file)
    if not by_id:
        return {"judged": 0, "votes": None, "faithful": None, "claim_support": None,
                "omissions": None}
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    faithful = [majority([v["scores"]["faithful"] for v in vs]) for vs in by_id.values()]
    sup = [mean(x) for x in ([v["scores"]["claim_support"] for v in vs
                              if v["scores"]["claim_support"] is not None]
                             for vs in by_id.values()) if x]
    om = [mean([v["scores"]["n_omissions"] for v in vs]) for vs in by_id.values()]
    return {"judged": len(by_id),
            "votes": round(mean([len(vs) for vs in by_id.values()]), 1),
            "faithful": round(100 * sum(faithful) / len(faithful), 1),
            "claim_support": round(100 * mean(sup), 1) if sup else None,
            "omissions": round(mean(om), 2)}


# ------------------------------------------------------------------ calibration

def export_labels(n: int, out: Path, seed: int = 7) -> int:
    """A labelling sheet: n judged outputs, drawn across every results file, with the
    judge's verdict hidden so labellers are not anchored by it."""
    sources = {ex["id"]: ex["source"] for ex in B.load_examples()}
    pool = []
    for f in sorted(RB.OUT_DIR.glob("*.jsonl")):
        latest = RB.latest_by_id(RB.read_records(f))
        for i in read_judgments(f):
            if i in latest:
                pool.append((f.name, latest[i]))
    random.Random(seed).shuffle(pool)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["results_file", "id", "source", "allowed_background", "output",
                    "human_faithful (yes/no)", "human_notes"])
        for name, rec in pool[:n]:
            w.writerow([name, rec["id"], sources[rec["id"]], background_for(rec),
                        rec["output"], "", ""])
    return min(n, len(pool))


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(labels_csv: Path) -> dict:
    """Judge vs people on the labelled sheet: accuracy and Cohen's kappa on 'faithful'."""
    human, judge = [], []
    with labels_csv.open() as fh:
        for row in csv.DictReader(fh):
            h = (row.get("human_faithful (yes/no)") or "").strip().lower()
            if h not in ("yes", "no"):
                continue
            j = read_judgments(RB.OUT_DIR / row["results_file"]).get(row["id"])
            if j is None:
                continue
            human.append(h == "yes")
            judge.append(bool(j["faithful_majority"]))   # the verdict that is reported
    if not human:
        return {"n": 0}
    acc = sum(h == j for h, j in zip(human, judge)) / len(human)
    return {"n": len(human), "accuracy": round(acc, 3),
            "cohen_kappa": round(cohen_kappa(human, judge), 3),
            "targets": "accuracy >= 0.80, kappa >= 0.6"}


# ------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=["test", "dev"], default="test")
    ap.add_argument("--only", help="judge only results files whose name contains this")
    ap.add_argument("--limit", type=int, help="first N examples per results file")
    ap.add_argument("--model", default=JUDGE_MODEL, help="judge model (keep it fixed!)")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--votes", type=int, default=VOTES,
                    help=f"judgments per output; faithful = majority (default {VOTES})")
    ap.add_argument("--export-labels", type=int, metavar="N")
    ap.add_argument("--agreement", type=Path, metavar="CSV")
    args = ap.parse_args(argv)

    if args.agreement:
        print(json.dumps(agreement(args.agreement), indent=1))
        return 0
    if args.export_labels:
        out = REPO / "results" / "judge" / "labels_to_fill.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"wrote {export_labels(args.export_labels, out)} rows to {out}")
        return 0

    RB.load_env()
    sources = {ex["id"]: ex["source"] for ex in B.load_examples(args.dataset)}
    judge_fn = make_judge_fn(args.model)
    files = [f for f in sorted(RB.out_dir_for(args.dataset).glob("*.jsonl"))
             if not args.only or args.only in f.name]
    for f in files:
        c = judge_file(f, sources, judge_fn, args.model, limit=args.limit, sleep_s=args.sleep,
                       votes=args.votes)
        if c["stopped"]:
            print("Daily quota used up: stopping. Run the same command later to continue.")
            return 2
    print("\nResults with faithfulness:  python src/eval/run_batch.py --summary"
          + (f" --dataset {args.dataset}" if args.dataset != "test" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
