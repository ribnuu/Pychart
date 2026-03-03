import json
import time
from pathlib import Path

import streamlit as st

from runner.run_code import run_user_code
from rag.retriever import retrieve
from utils.prompts import build_rag_grounded_prompt
from model.generator import TutorGenerator
from utils.parsers import parse_model_output

# --------------------------------------------------
# Page config (must be first)
# --------------------------------------------------
st.set_page_config(
    page_title="Python Debugging Tutor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# Small helper: logging (Step 90%)
# --------------------------------------------------
def log_interaction(data: dict) -> None:
    log_path = Path("logs/interactions.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    data["timestamp"] = time.time()
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


# --------------------------------------------------
# Session state defaults (Fix #2)
# --------------------------------------------------
if "run_result" not in st.session_state:
    st.session_state.run_result = None

if "error_output" not in st.session_state:
    st.session_state.error_output = ""

if "retrieved_cases" not in st.session_state:
    st.session_state.retrieved_cases = []

if "tutor_result" not in st.session_state:
    st.session_state.tutor_result = None

if "last_action" not in st.session_state:
    st.session_state.last_action = ""

# Optional: keep a generator cached across reruns (faster UX)
if "generator" not in st.session_state:
    st.session_state.generator = None


# --------------------------------------------------
# Styling (more “ChatGPT-like” feel)
# --------------------------------------------------
st.markdown(
    """
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1, h2, h3 { letter-spacing: -0.02em; }
    .muted { color: rgba(49, 51, 63, 0.65); font-size: 0.95rem; }
    .pill {
        display:inline-block; padding: 0.25rem 0.6rem; border-radius: 999px;
        background: rgba(0,0,0,0.05); font-size: 0.85rem;
        margin-left: 0.35rem;
    }
    .card {
        border: 1px solid rgba(0,0,0,0.06);
        border-radius: 14px;
        padding: 16px 16px 10px 16px;
        background: rgba(255,255,255,0.6);
    }
    .card + .card { margin-top: 12px; }
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Top bar (A)
# --------------------------------------------------
st.markdown(
    """
    <div style="text-align:center; margin-top: 0.25rem;">
        <h1 style="margin-bottom:0.2rem;">🐍 Python Debugging Tutor</h1>
        <div class="muted">
            CodeT5+ (QLoRA) + Retrieval-Augmented Generation
            <span class="pill">Dataset: train/valid/test.jsonl</span>
            <span class="pill">RAG: FAISS + MiniLM</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.divider()

# --------------------------------------------------
# Layout
# --------------------------------------------------
left_col, right_col = st.columns([1.25, 1], gap="large")

# ==================================================
# LEFT COLUMN — Code + Execution
# ==================================================
with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📝 Code Editor")

    code_input = st.text_area(
        label="Enter Python code",
        height=320,
        value="x = [1, 2, 3]\nprint x",
    )

    # Fix #3 — Intelligent button disabling
    run_disabled = not code_input.strip()
    
    # Enable Ask Tutor if we have a run result and it failed
    ask_enabled = bool(st.session_state.run_result) and (st.session_state.run_result.ok is False)
    
    # Debug: uncomment to see state
    # st.write(f"DEBUG: run_result={st.session_state.run_result}, ask_enabled={ask_enabled}")

    b1, b2, b3 = st.columns([1, 1, 1], gap="small")
    with b1:
        run_clicked = st.button("▶ Run Code", use_container_width=True, disabled=run_disabled)
    with b2:
        tutor_clicked = st.button("🤖 Ask Tutor", use_container_width=True, disabled=not ask_enabled)
    with b3:
        clear_clicked = st.button("🧹 Clear", use_container_width=True)

    if clear_clicked:
        st.session_state.error_output = ""
        st.session_state.run_result = None
        st.session_state.tutor_result = None
        st.session_state.retrieved_cases = []
        st.session_state.last_action = "clear"
        st.rerun()

    # -------------------------------
    # Run code (Step 60)
    # -------------------------------
    if run_clicked:
        t0 = time.time()
        with st.spinner("Running code (sandboxed)..."):
            result = run_user_code(code_input)
            st.session_state.run_result = result
            st.session_state.error_output = result.stderr if not result.ok else ""
            st.session_state.last_action = "run_code"

        log_interaction(
            {
                "action": "run_code",
                "ok": bool(result.ok),
                "return_code": int(result.return_code),
                "stdout": result.stdout,
                "stderr": result.stderr,
                "elapsed_sec": round(time.time() - t0, 4),
            }
        )
        st.rerun()  # Force UI update so Ask Tutor button enables

    st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------
    # Error output panel (Fix #4)
    # -------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("❌ Runtime Error Output")

    if st.session_state.run_result is None:
        st.info("Click **Run Code** to execute your snippet and capture stdout/stderr.")
    else:
        if st.session_state.error_output:
            st.error("Runtime error detected:")
            st.code(st.session_state.error_output, language="text")
        else:
            st.success("No runtime error detected.")
            # Show stdout if available (nice UX)
            if getattr(st.session_state.run_result, "stdout", "").strip():
                st.markdown("**Program Output (stdout)**")
                st.code(st.session_state.run_result.stdout, language="text")

    st.markdown("</div>", unsafe_allow_html=True)

# ==================================================
# RIGHT COLUMN — Tutor + RAG
# ==================================================
with right_col:
    # Debugging Tutor
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧠 Debugging Tutor")

    if tutor_clicked:
        if not st.session_state.run_result or st.session_state.run_result.ok:
            st.warning("Run the code first and make sure there is an error.")
        else:
            t0 = time.time()

            with st.spinner("Retrieving similar cases (RAG)..."):
                cases = retrieve(
                    code_input,
                    st.session_state.error_output,
                    k=3,
                )
                st.session_state.retrieved_cases = cases

            with st.spinner("Generating grounded fix + steps..."):
                prompt = build_rag_grounded_prompt(
                    user_buggy_code=code_input,
                    runtime_error_output=st.session_state.error_output,
                    retrieved_examples=cases,
                    mode="runtime",
                )

                # Cache generator (faster, feels “app-like”)
                if st.session_state.generator is None:
                    st.session_state.generator = TutorGenerator(use_4bit=False)

                raw_output = st.session_state.generator.generate_answer(prompt)
                parsed = parse_model_output(raw_output)
                st.session_state.tutor_result = parsed
                st.session_state.last_action = "ask_tutor"

            log_interaction(
                {
                    "action": "ask_tutor",
                    "buggy_code": code_input,
                    "runtime_error": st.session_state.error_output,
                    "retrieved": [
                        {"id": int(c["id"]), "score": float(c["score"])} for c in cases
                    ],
                    "model_raw_preview": raw_output[:1200],
                    "fixed_code": parsed.fixed_code,
                    "explanation_steps": parsed.explanation_steps,
                    "elapsed_sec": round(time.time() - t0, 4),
                }
            )

    # Small hint text
    st.caption("Tip: Click **Run Code** first. Then **Ask Tutor** uses RAG + CodeT5+ to generate a grounded fix.")

    st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------
    # RAG panel (E)
    # -------------------------------
    if st.session_state.retrieved_cases:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📚 Retrieved Similar Cases (RAG Transparency)")

        for case in st.session_state.retrieved_cases:
            cid = case["id"]
            score = case["score"]
            with st.expander(f"CASE_ID {cid} | similarity={score:.3f}"):
                st.markdown("**Buggy Code**")
                st.code(case["buggy_code"], language="python")

                st.markdown("**Fixed Code**")
                st.code(case["fixed_code"], language="python")

                st.markdown("**Explanation (from dataset)**")
                st.text(case["explanation_steps"])

        st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------
    # Tutor output panel (F)
    # -------------------------------
    if st.session_state.tutor_result:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("✅ Suggested Fix")

        st.markdown("**Fixed Code**")
        st.code(st.session_state.tutor_result.fixed_code, language="python")

        st.markdown("**Step-by-step Explanation**")
        st.text(st.session_state.tutor_result.explanation_steps)

        st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------
    # Placeholders for future steps (G)
    # -------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔍 XAI Highlights")
    st.info("Coming in Step 5 (Explainable Attention / Rationale)")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🎯 Hint Level Control")
    st.info("Coming in Step 6 (Reinforcement Learning)")
    st.markdown("</div>", unsafe_allow_html=True)
