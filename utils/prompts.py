# utils/prompts.py
from __future__ import annotations

from typing import List, Dict, Any, Optional


def safe_typos_fix(text: str) -> str:
    """
    Minor helper to avoid accidental formatting mistakes in big prompt strings.
    Keeps the prompt stable and readable.
    """
    return text.replace("\r\n", "\n").strip()


def _format_retrieved_cases(cases: List[Dict[str, Any]], max_chars_each: int = 1800) -> str:
    blocks = []
    for c in cases:
        cid = int(c.get("id", -1))
        score = float(c.get("score", 0.0))

        buggy = (c.get("buggy_code") or "").strip()
        err = (c.get("error_message") or "").strip()
        fixed = (c.get("fixed_code") or "").strip()
        steps = (c.get("explanation_steps") or "").strip()

        def trunc(x: str) -> str:
            x = x.strip()
            if len(x) <= max_chars_each:
                return x
            return x[:max_chars_each] + "\n... [TRUNCATED]"

        block = (
            f"[CASE_ID: {cid} | score: {score:.4f}]\n"
            f"BUGGY_CODE:\n{trunc(buggy)}\n\n"
            f"ERROR_MESSAGE:\n{trunc(err)}\n\n"
            f"FIXED_CODE:\n{trunc(fixed)}\n\n"
            f"EXPLANATION_STEPS:\n{trunc(steps)}\n"
        )
        blocks.append(block)

    return "\n" + ("-" * 70) + "\n" + "\n".join(blocks) + "\n" + ("-" * 70) + "\n"


def build_rag_grounded_prompt(
    user_buggy_code: str,
    runtime_error_output: str,
    retrieved_examples: List[Dict[str, Any]],
    mode: str = "runtime",  # "runtime" or "tests"
    extra_instruction: Optional[str] = None,
) -> str:
    """
    Build a single prompt that:
    - includes retrieved examples (RAG grounding)
    - forces strict output format (FIXED_CODE + EXPLANATION)
    - forces citing example IDs to reduce hallucinations
    """

    user_buggy_code = (user_buggy_code or "").strip()
    runtime_error_output = (runtime_error_output or "").strip()

    retrieved_block = _format_retrieved_cases(retrieved_examples)

    task_line = (
        "You are a Python debugging tutor. Fix the user's buggy code and explain step-by-step."
        if mode == "runtime"
        else "You are a Python debugging tutor. Fix the user's code so that all unit tests pass and explain step-by-step."
    )

    grounding_rules = """
GROUNDING RULES (IMPORTANT):
- Use ONLY the retrieved cases as evidence for your fix strategy.
- In your explanation, explicitly cite which CASE_ID(s) guided your solution.
- If retrieved cases are insufficient, say: "INSUFFICIENT_CONTEXT" and still give your best fix cautiously.
- Do NOT invent APIs, libraries, or functions not present in the user code unless absolutely necessary.
""".strip()

    output_format_rules = """
OUTPUT FORMAT (MUST FOLLOW EXACTLY):
FIXED_CODE:
<put the full corrected python code here>

EXPLANATION:
1) <step 1>
2) <step 2>
3) <step 3>
...

Include a line in EXPLANATION that cites evidence like:
"Grounded by CASE_ID: 12, 44"
""".strip()

    safety_rules = """
SAFETY:
- Return ONLY the FIXED_CODE and EXPLANATION sections.
- Do not add any other headers or commentary.
""".strip()

    prompt = f"""
{task_line}

{grounding_rules}

{output_format_rules}

{safe_typos_fix(safety_rules)}

RETRIEVED EXAMPLES (RAG CONTEXT):
{retrieved_block}

USER BUGGY CODE:
{user_buggy_code}

{"RUNTIME ERROR OUTPUT:" if mode == "runtime" else "TEST FAILURE OUTPUT:"}
{runtime_error_output}
""".strip()

    if extra_instruction:
        prompt += "\n\nADDITIONAL INSTRUCTION:\n" + extra_instruction.strip()

    return prompt
