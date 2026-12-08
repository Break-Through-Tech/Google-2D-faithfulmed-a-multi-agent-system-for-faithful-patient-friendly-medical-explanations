"""The single-model baseline as a function, so it runs on any model and from the batch runner.

Same prompt, same examples and same settings as notebooks/baseline_single_gemini.ipynb:
one call per example, temperature 0, no agents. src/tests/test_batch_offline.py checks the
prompt still matches the notebook's word for word, so the two cannot drift apart.

    from baseline import load_examples, run_baseline
    examples = load_examples()                       # the 40 frozen MedAESQA examples
    out = run_baseline(examples[0]["source"], model="gemini-3.5-flash")
    out["output"], out["latency_s"], out["error"], out["usage"]

Models
------
A plain name ("gemini-3.5-flash", "gemma-3-27b-it") goes to Google AI Studio with
GEMINI_API_KEY. A name with a provider prefix ("groq/llama-3.3-70b-versatile") goes
through LiteLLM, which needs `pip install litellm` and that provider's key (GROQ_API_KEY).
Or pass your own generate_fn(prompt) -> {"text", "usage"}.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src" / "agents") not in sys.path:
    sys.path.insert(0, str(REPO / "src" / "agents"))
from thinking import thinking_config  # noqa: E402   one thinking setting for every call
GOLD = REPO / "data" / "medaesqa" / "medaesqa_v1.json"
EXPECTED_SHA = "a062742c1678b4379121ad030a06bda574afd376f331df41575938dd9849c383"
DEV = REPO / "data" / "dev" / "dev_set.json"
DEV_SHA = "44c11580159ce0b37eb70e12986f1c395870be93dcc0c49622205c72d9684df5"
MIN_WORDS = 20   # the notebook skips expert answers shorter than this

PROMPT = """You are helping a patient understand medical information.

Rewrite the SOURCE below so a patient can understand it.

Rules:
- Write at a 6th to 8th grade reading level. Short sentences. Common words.
- Use ONLY facts that appear in the SOURCE. Do not add anything.
- Do not leave out any medical fact that is in the SOURCE.
- Remove citation markers like [12345678].
- If the SOURCE says something is uncertain, keep that uncertainty.
- Write plain prose. No headings, no bullet points, no preamble.

SOURCE:
{source}

Patient-friendly version:"""

PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ the frozen examples

def strip_citations(text: str) -> str:
    """Remove [12345678] markers, then fix the spaces they leave behind."""
    text = re.sub(r"\[\s*\d{6,9}(?:\s*,\s*\d{6,9})*\s*\]", "", text or "")
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def load_examples(dataset: str = "test", verify: bool = True) -> list[dict]:
    """The frozen examples, in file order. Refuses to run if the file changed.

    dataset="test": the 40 MedAESQA examples. Report numbers come from these only.
    dataset="dev":  30 MedQuAD answers for tuning prompts (src/eval/make_dev_set.py).
    """
    if dataset == "dev":
        path, expected = DEV, DEV_SHA
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Build it: python src/eval/make_dev_set.py")
    elif dataset == "test":
        path, expected = GOLD, EXPECTED_SHA
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download medaesqa_v1.json from https://osf.io/ydbzq "
                "into data/medaesqa/ (see data/README.md).")
    else:
        raise ValueError(f"dataset={dataset!r}: use 'test' or 'dev'")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if verify and digest != expected:
        raise ValueError(f"{dataset} set changed.\n  expected {expected}\n  got      {digest}")
    if dataset == "dev":
        return json.loads(path.read_text())["examples"]
    raw = json.loads(path.read_text())
    items = raw if isinstance(raw, list) else list(raw.values())
    examples = []
    for it in items:
        source = strip_citations(it["expert_curated_answer"])
        if len(source.split()) < MIN_WORDS:
            continue
        examples.append({
            "id": str(it["question_id"]),
            "question": it["question"],
            "source": source,
            "specialty": (it.get("question_frame") or {}).get("Specialty"),
            "focus": (it.get("question_frame") or {}).get("Focus") or "",
        })
    return examples


# ------------------------------------------------------------------ model calls

def is_daily_quota_error(msg: str) -> bool:
    """A used-up daily quota. Waiting or retrying will not help until it resets."""
    m = (msg or "").lower()
    return "perday" in m.replace(" ", "") or "per day" in m or "daily quota" in m


def _usage_dict(meta) -> dict:
    """Token counts from a google-genai usage_metadata object (any field may be None)."""
    if meta is None:
        return {}
    return {"input": getattr(meta, "prompt_token_count", None) or 0,
            "output": getattr(meta, "candidates_token_count", None) or 0,
            "thinking": getattr(meta, "thoughts_token_count", None) or 0}


def make_generate_fn(model: str, temperature: float = 0.0) -> Callable[[str], dict]:
    """generate_fn(prompt) -> {"text": str, "usage": {...}}. Raises on failure."""
    if "/" in model:   # provider/model: an external model through LiteLLM
        try:
            import litellm
        except ImportError as e:
            raise ImportError(f"{model} needs LiteLLM: pip install litellm") from e

        def generate(prompt: str) -> dict:
            resp = litellm.completion(model=model, temperature=temperature,
                                      messages=[{"role": "user", "content": prompt}])
            u = getattr(resp, "usage", None)
            return {"text": resp.choices[0].message.content or "",
                    "model": getattr(resp, "model", None) or model,
                    "usage": {"input": getattr(u, "prompt_tokens", 0) or 0,
                              "output": getattr(u, "completion_tokens", 0) or 0,
                              "thinking": 0}}
        return generate

    from google import genai
    from google.genai import types
    client = genai.Client()   # GEMINI_API_KEY / GOOGLE_API_KEY from the environment

    def generate(prompt: str) -> dict:
        resp = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature,
                                               thinking_config=thinking_config("baseline")))
        return {"text": resp.text or "", "usage": _usage_dict(resp.usage_metadata),
                "model": getattr(resp, "model_version", None) or model}
    return generate


def run_baseline(source: str, model: str = "gemini-3.5-flash",
                 generate_fn: Optional[Callable[[str], dict]] = None,
                 max_retries: int = 5, base_delay: float = 2.0) -> dict:
    """One baseline call on one source text. Never raises: errors come back in "error".

    Retries rate limits and busy servers with backoff, like the notebook, but not a
    used-up daily quota, which no amount of waiting fixes today.
    """
    generate_fn = generate_fn or make_generate_fn(model)
    prompt = PROMPT.format(source=source)
    delay, t0 = base_delay, time.time()
    for attempt in range(1, max_retries + 1):
        try:
            out = generate_fn(prompt)
            return {"output": (out.get("text") or "").strip(),
                    "latency_s": round(time.time() - t0, 2), "error": None,
                    "attempts": attempt, "usage": out.get("usage") or {}, "calls": attempt,
                    "model": out.get("model")}
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            transient = any(k in msg.lower() for k in
                            ("429", "resource_exhausted", "rate", "503", "unavailable", "500"))
            if transient and not is_daily_quota_error(msg) and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            return {"output": "", "latency_s": round(time.time() - t0, 2),
                    "error": msg[:2000], "attempts": attempt, "usage": {}, "calls": attempt}
