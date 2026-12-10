"""Offline tests for the clinic demo (src/demo/clinic/server.py). No API calls: the end-to-end
part replays the saved real run in src/demo/clinic/recordings/.

    python src/tests/test_clinic_demo.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("clinic_server", ROOT / "src" / "demo" / "clinic" / "server.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
from fastapi.testclient import TestClient  # noqa: E402

PASSED = FAILED = 0


def check(name, ok):
    global PASSED, FAILED
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    PASSED, FAILED = PASSED + bool(ok), FAILED + (not ok)


print("text helpers")
text = "WBC 13.2 x10^9/L. HbA1c 7.9%. No fever."
check("a decimal point does not end a sentence", len(S.split_sents(text)) == 3)
check("numbers in HbA1c and list markers are not counted", S.cores("1. HbA1c 7.9% for 4 days.") == {"7.9", "4"})
defs = ('- topic_id 1 | EXACT | matched "HbA1c; A1C" | title "A1C"\n'
        "  definition: A1C is a blood test . It measures blood sugar , over 3 months.")
spans, gloss = S.text_spans("HbA1c 7.9%.", "Your HbA1c was 7.9%.", defs)
check("a glossary entry that matches two terms gives both terms", [g["term"] for g in gloss] == ["HbA1c", "A1C"])
check("definitions are tidied for the patient view", gloss[0]["definition"] == "A1C is a blood test. It measures blood sugar, over 3 months.")
new, span, what = S.mutate("You take azithromycin, 500 mg on day 1.", "dose")
check("the dose stress test changes 500 mg to 50 mg", "50 mg" in new and "500 mg" not in new)

print("samples")
# one client session for the whole test, so the replay task keeps running between requests
client = TestClient(S.app).__enter__()
samples = client.get("/api/samples").json()
check("four synthetic patients", [s["name"] for s in samples] == ["Maria Alvarez", "Robert Chen", "Dana Brooks", "James Walker"])
check("notes are records, the portal reply is general health text",
      [s["kind"] for s in samples] == ["record", "record", "record", "general"])
check("Maria has a saved run to replay", samples[0]["replay"] is True)

print("replay, review, send (end to end, no API calls)")
S.REPLAY_SECONDS = 0.5
run = client.post("/api/run", json={"note": samples[0]["text"], "kind": "record", "mode": "replay"}).json()
check("the run is a replay", run["mode"] == "replay")
events = []
with client.stream("GET", f"/api/stream/{run['id']}") as r:
    for line in r.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
            if events[-1]["type"] == "done":
                break
result = next((e for e in events if e["type"] == "result"), None)
check("the replay streams agent steps and a result", result is not None and any(e["type"] == "step" for e in events))
kinds = {f["kind"] for s in result["sentences"] for f in s["flags"]}
check("the saved run flags a number from a definition and a planned test told as done", {"number", "timing"} <= kinds)
check("every number and every 'no' from the note is kept",
      result["numbers"]["kept"] == result["numbers"]["total"] and result["negations"]["kept"] == result["negations"]["total"])
timing = next(s for s in result["sentences"] if any(f["kind"] == "timing" for f in s["flags"]))
edited = " ".join(s["text"] for s in result["sentences"] if s is not timing)
chk = client.post("/api/check", json={"run_id": result["run_id"], "text": edited}).json()
check("removing the wrong sentence passes the guards", chk["ok"] and not any(f["kind"] == "timing" for s in chk["sentences"] for f in s["flags"]))
broken = edited.replace("500 mg", "50 mg")
chk2 = client.post("/api/check", json={"run_id": result["run_id"], "text": broken}).json()
check("an edit that changes a dose is caught by the guards", not chk2["ok"])
stress = client.post("/api/stress", json={"run_id": result["run_id"], "kind": "drop", "judge": False}).json()
check("deleting a medicine is caught by the guards", stress["guards_caught"])
sent = client.post("/api/send", json={"run_id": result["run_id"], "text": edited, "clinician": "Dr. Rivera"}).json()
report = client.get(f"/api/report/{result['run_id']}").json()
check("the report records the approval and the approved text",
      sent["ok"] and report["clinician_approval"]["text"] == edited)
bench = client.get("/api/benchmark").json()
check("the results tab uses the leaderboard (40 answers, both systems)",
      bench["n"] == 40 and len(bench["pipeline"]["grades"]) == 40 and bench["baseline"]["faithful_pct"] is not None)

print(f"\n{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
