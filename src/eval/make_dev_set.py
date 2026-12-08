"""Build the development set: 30 MedQuAD answers to tune prompts on, instead of the test set.

Tuning prompts on the 40 frozen MedAESQA examples and then reporting on the same 40
would overstate every result. So prompt changes are tried here first, and the frozen
40 are run only for the numbers that go in the report.

    python src/eval/make_dev_set.py      # needs MedQuAD unpacked under data/medquad/

MedQuAD (https://github.com/abachaa/MedQuAD) is pinned to one commit, and the selection
is deterministic, so everyone who runs this gets the same file and the same SHA-256
(checked by baseline.load_examples("dev")). Download the pinned version with:

    mkdir -p data/medquad && curl -sSL https://codeload.github.com/abachaa/MedQuAD/tar.gz/\
577bd37b96c02d1833b2c9eed2de9f96964e96cb | tar -xz -C data/medquad

Selection, chosen to look like the test set (MedAESQA expert answers: 37-187 words,
median 78; Flesch-Kincaid 6.0-18.5, median 11.7):
  - consumer-health answers from the NIH sources whose answers were not redacted (not
    the MedlinePlus subsets, which are empty for copyright and are also our glossary)
  - one prose paragraph, 40-190 words, no bullet lists
  - Flesch-Kincaid grade 10 or above, so there is something to simplify
  - one answer per topic, and no topic that appears in the 40 test examples
  - 30 answers, spread across the sources in turn, in a seeded random order
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "eval"))
import baseline as B  # noqa: E402

MEDQUAD_COMMIT = "577bd37b96c02d1833b2c9eed2de9f96964e96cb"
MEDQUAD_DIR = REPO / "data" / "medquad" / f"MedQuAD-{MEDQUAD_COMMIT}"
OUT = REPO / "data" / "dev" / "dev_set.json"
SOURCES = ["1_CancerGov_QA", "2_GARD_QA", "3_GHR_QA", "5_NIDDK_QA", "6_NINDS_QA",
           "7_SeniorHealth_QA", "8_NHLBI_QA_XML", "9_CDC_QA"]
N, SEED, MIN_WORDS, MAX_WORDS, MIN_GRADE = 30, 2026, 40, 190, 10.0


def _answers(folder: Path):
    for path in sorted(folder.glob("*.xml")):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        focus = (root.findtext("Focus") or "").strip()
        for pair in root.iter("QAPair"):
            q, a = pair.find("Question"), pair.find("Answer")
            if q is None or a is None:
                continue
            yield {"qid": q.attrib.get("qid", ""), "qtype": q.attrib.get("qtype", ""),
                   "question": (q.text or "").strip(), "answer": a.text or "",
                   "focus": focus, "source": folder.name.split("_", 1)[1].removesuffix("_QA")
                   .removesuffix("_QA_XML")}


def _eligible(row: dict, test_text: str) -> bool:
    import textstat
    raw = row["answer"]
    if not raw.strip() or re.search(r"\n\s*[-•*]\s|\n\s*\d+\.\s", raw):
        return False
    text = " ".join(raw.split())
    if text.endswith(":") or not MIN_WORDS <= len(text.split()) <= MAX_WORDS:
        return False
    focus = row["focus"].lower()
    if not focus or focus in test_text:
        return False
    return textstat.flesch_kincaid_grade(text) >= MIN_GRADE


def build() -> list[dict]:
    if not MEDQUAD_DIR.exists():
        sys.exit(f"{MEDQUAD_DIR} not found. See the download line at the top of this file.")
    test = B.load_examples("test")
    test_text = " ".join((e["question"] + " " + e["source"]).lower() for e in test)
    rng = random.Random(SEED)
    pools = []
    for name in SOURCES:
        seen, pool = set(), []
        for row in _answers(MEDQUAD_DIR / name):
            if row["focus"].lower() not in seen and _eligible(row, test_text):
                seen.add(row["focus"].lower())
                pool.append(row)
        rng.shuffle(pool)
        pools.append(pool)
    picked, used_focus = [], set()
    while len(picked) < N and any(pools):
        for pool in pools:
            while pool and pool[0]["focus"].lower() in used_focus:
                pool.pop(0)
            if pool and len(picked) < N:
                row = pool.pop(0)
                used_focus.add(row["focus"].lower())
                picked.append(row)
    return [{"id": f"dev-{r['qid']}", "question": r["question"],
             "source": " ".join(r["answer"].split()), "specialty": r["source"],
             "focus": r["focus"], "qtype": r["qtype"]} for r in picked]


def main() -> int:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"medquad_commit": MEDQUAD_COMMIT, "seed": SEED,
                               "examples": rows}, indent=1) + "\n")
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    by_source = {}
    for r in rows:
        by_source[r["specialty"]] = by_source.get(r["specialty"], 0) + 1
    print(f"wrote {len(rows)} examples to {OUT.relative_to(REPO)}\nsha256 {sha}\n{by_source}")
    if sha != B.DEV_SHA:
        print(f"NOTE: baseline.DEV_SHA is {B.DEV_SHA}; set it to the sha above to freeze this set.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
