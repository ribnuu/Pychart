# utils/parsers.py
from __future__ import annotations
from dataclasses import dataclass
import re

@dataclass
class ParsedOutput:
    fixed_code: str
    explanation_steps: str
    raw: str

def _clean(s: str) -> str:
    return s.strip().replace("\r\n", "\n")

def parse_model_output(text: str) -> ParsedOutput:
    """
    Accepts either:
      FIXED_CODE: ... EXPLANATION: ...
    or:
      FIXED_CODE: ... EXPLANATION_STEPS: ...

    Also trims if the model repeats content.
    """
    raw = _clean(text)

    # Normalize header variants
    raw_norm = raw.replace("EXPLANATION_STEPS:", "EXPLANATION:")

    # Find first FIXED_CODE block
    m_fix = re.search(r"FIXED_CODE:\s*(.*)", raw_norm, flags=re.DOTALL)
    if not m_fix:
        return ParsedOutput(fixed_code="", explanation_steps="", raw=raw)

    after_fix = m_fix.group(1)

    # Split at first EXPLANATION:
    parts = re.split(r"\n\s*EXPLANATION:\s*\n", after_fix, maxsplit=1)
    fixed = parts[0].strip()

    expl = ""
    if len(parts) > 1:
        expl = parts[1].strip()

        # If model repeats a second FIXED_CODE:, cut it off
        expl = re.split(r"\n\s*FIXED_CODE:\s*\n", expl, maxsplit=1)[0].strip()

    # Also cut fixed if it contains another USER BUGGY CODE etc.
    fixed = re.split(r"\n\s*USER BUGGY CODE:\s*\n", fixed, maxsplit=1)[0].strip()

    return ParsedOutput(fixed_code=fixed, explanation_steps=expl, raw=raw)
