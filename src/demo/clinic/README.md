# Clinic demo

The FaithfulMed pipeline shown the way a doctor and a patient would use it. It runs the same
pipeline as `src/demo/app.py` and the leaderboard (`notebooks/adk_pipeline.py`). All patients
are synthetic; there is no real patient data.

## Run it

From the repo root, with your key in `.env` (same as the leaderboard):

```bash
pip install -r requirements.txt
python src/demo/clinic/server.py
```

Then open one of these:

- http://127.0.0.1:8100 runs Gemini live (about 30 to 60 seconds a run).
- http://127.0.0.1:8100/?replay plays back a saved real run when the note has one (Maria
  Alvarez does), so a recorded demo shows the same result every take. The page labels it
  "Replay of a real run".

Settings: `FM_MODEL` (default: the pipeline's `DEFAULT_MODEL`), `FM_RAG` (default `exact` if the
MedlinePlus index in `chroma/` exists, otherwise `off`), `FM_PORT` (default 8100), and
`FM_FORCE_IPV4=1` for networks where IPv6 to Google hangs.

## What is on the page

- **Clinician.** Today's patients: a discharge summary, a clinic visit, a CT report and a reply to
  a portal question, plus "New patient" (Gemini writes a fictional note) and "Paste your own
  note". "Write patient explanation" runs the agents and shows each one live. The draft
  appears next to the note: pointing at a sentence highlights its source in the note, and
  possible problems are flagged in yellow (a number that is not in the note, a planned test
  described as done, a change in certainty). The doctor edits, removes or marks each flagged
  sentence as reviewed; every edit is re-checked by the plain-code guards
  (`final_check_agent.deterministic_check`). "Approve and send" stays locked until every
  flag is handled.
- **Patient.** A phone with the patient portal: medical words open their MedlinePlus
  definition, any sentence shows the doctor's original words, and the patient can send a
  question that appears in the clinician view.
- **Behind the scenes.** The pipeline diagram, a step-by-step trace of the last run (time, AI
  calls and what each agent produced), stress tests that break the text on purpose (change a
  dose, flip a "no", add or delete a medicine) to see whether the guards and the AI judge
  catch it, and the leaderboard results.

## Files

| File | What it is |
|---|---|
| `server.py` | FastAPI app: streams agent events (Server-Sent Events), re-checks edits, runs the stress tests, records runs |
| `index.html` | The whole page (no build step) |
| `leaderboard_results.json` | The numbers from `notebooks/leaderboard.ipynb` (run of 2026-12-07) shown in the results tab |
| `recordings/pinned-*.json` | The saved real run used by `?replay` (Maria Alvarez, recorded 2026-12-08 with gemini-3.5-flash-lite) |

Every live run is also saved as `recordings/run-*.json`; those files and `feedback.jsonl`
(messages typed into the page) are ignored by git. To make a new run the replay, copy it to
`recordings/pinned-<same note key>.json`.

## Endpoints

`GET /api/samples`, `POST /api/run` (`note`, `kind`, `mode`), `GET /api/stream/{id}`,
`POST /api/check` (re-check an edited text), `POST /api/send`, `POST /api/stress`,
`POST /api/generate`, `POST|GET /api/feedback`, `GET /api/report/{id}`, `GET /api/benchmark`.

The offline test is `src/tests/test_clinic_demo.py`.
