"""How much Gemini "thinks" before answering, per agent, from one setting.

Thinking tokens are billed as output and were most of the spend in the first real runs
(53% of the pipeline's tokens on MedAESQA question 116, 82% of the baseline's). But
capping them everywhere is not safe: with thinking at "minimal" for every agent, the
pipeline told the reader "You have obstructive sleep apnea" (the source never says so),
and the Verifier and FinalCheck both passed it.

So thinking is only capped where a deterministic check blocks the mistakes that matter:

    guarded (the default)  Readability at minimal; everything else at the model's own level.
                           Readability's fact check rejects any pass that changes a number
                           or drops a negation, and the FinalCheck (not capped) reads its
                           output. The checks, the Extractor, the Simplifier (whose checks
                           only flag, never block), the Refiners and the baseline keep the
                           model default.
    default                every call at the model's own level (no cap).
    minimal|low|medium|high   every call at that level (for experiments only).
    readability=minimal,simplifier=low   per agent; agents not listed keep the default.

Set it with FAITHFULMED_THINKING (or run_batch.py --thinking). Read at call time.
Record it with every result: it changes the numbers.
"""
from __future__ import annotations

import os

LEVELS = ("default", "minimal", "low", "medium", "high")
AGENTS = ("baseline", "extractor", "simplifier", "verifier", "refiner", "readability",
          "finalcheck", "finalrefiner", "finalrecheck")
PRESETS = {"guarded": "readability=minimal"}
DEFAULT_POLICY = "guarded"


def policy() -> str:
    """The policy name as set, for file names and records (e.g. "guarded")."""
    return (os.environ.get("FAITHFULMED_THINKING") or DEFAULT_POLICY).strip().lower()


def _parse(value: str) -> dict:
    """{"*": level, agent: level, ...} from a policy string. Raises on anything unknown."""
    value = PRESETS.get(value, value)
    if "=" not in value:
        if value not in LEVELS:
            raise ValueError(f"FAITHFULMED_THINKING={value!r}: use guarded, one of "
                             f"{', '.join(LEVELS)}, or agent=level pairs")
        return {"*": value}
    out = {"*": "default"}
    for part in value.split(","):
        agent, _, level = (x.strip() for x in part.partition("="))
        if agent not in AGENTS or level not in LEVELS:
            raise ValueError(f"FAITHFULMED_THINKING: bad pair {part!r}. Agents: "
                             f"{', '.join(AGENTS)}. Levels: {', '.join(LEVELS)}")
        out[agent] = level
    return out


def thinking_level(agent: str | None = None) -> str:
    """The level for one agent (by name, any case), or the policy's level for all."""
    levels = _parse(policy())
    return levels.get((agent or "").lower(), levels["*"])


def thinking_config(agent: str | None = None):
    """A google-genai ThinkingConfig for this agent, or None for the model's own level."""
    level = thinking_level(agent)
    if level == "default":
        return None
    from google.genai import types
    return types.ThinkingConfig(thinking_level=level.upper())
