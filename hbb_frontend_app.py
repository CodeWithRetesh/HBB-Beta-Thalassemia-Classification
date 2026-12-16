from pathlib import Path
import io
import re

import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# HBB BETA-THALASSEMIA VARIANT CLASSIFICATION
# Frontend for the ClinVar-verified 1D-CNN model
# Input: reference + mutated DNA windows, exactly 101 bp each
# Scope: exactly one single-nucleotide substitution (SNV)
# ============================================================

st.set_page_config(
    page_title="HBB Variant Analysis | Beta-Thalassemia",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------
# Project configuration
# ----------------------------
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "hbb_proposed_cnn_verified.keras"
SEQUENCE_LENGTH = 101
DECISION_THRESHOLD = 0.50
BASE_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}

# ----------------------------
# Professional, restrained UI theme
# ----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --page: #F3F6FA;
        --surface: #FFFFFF;
        --ink: #172B4D;
        --muted: #5F7188;
        --line: #DCE4EE;
        --navy: #10243B;
        --navy-soft: #193B57;
        --teal: #087E83;
        --teal-soft: #E7F5F4;
        --green: #16794B;
        --green-soft: #EAF6EF;
        --red: #A63A3A;
        --red-soft: #FFF0EF;
        --amber: #8A5A12;
        --amber-soft: #FFF7E8;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(243, 246, 250, 0.92);
    }

    .block-container {
        max-width: 1260px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label {
        font-family: 'Inter', 'Segoe UI', Arial, sans-serif !important;
    }

    h2 {
        color: var(--ink) !important;
        font-weight: 750 !important;
        letter-spacing: -0.025em !important;
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color: var(--ink);
    }

    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        font-weight: 750;
    }

    .hero {
        background: linear-gradient(112deg, #10243B 0%, #173C58 68%, #126C70 100%);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 22px;
        padding: 34px 38px;
        margin-bottom: 24px;
        box-shadow: 0 12px 30px rgba(16,36,59,0.12);
    }

    .hero-kicker {
        color: #A9E6DF;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .hero-title {
        color: #FFFFFF;
        font-size: clamp(28px, 3vw, 39px);
        line-height: 1.16;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin: 0 0 13px 0;
    }

    .hero-description {
        color: #D9E5EF;
        max-width: 860px;
        font-size: 15px;
        line-height: 1.7;
        margin: 0;
    }

    .hero-tag {
        display: inline-block;
        margin-top: 20px;
        padding: 7px 12px;
        border: 1px solid rgba(169,230,223,0.35);
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        color: #D9F5F0;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.03em;
    }

    .section-heading {
        color: var(--ink);
        font-size: 19px;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 2px 0 5px 0;
    }

    .section-description {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.6;
        margin: 0 0 15px 0;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--surface);
        border: 1px solid var(--line) !important;
        border-radius: 17px !important;
        padding: 17px 18px 13px 18px;
        box-shadow: 0 4px 14px rgba(23,43,77,0.035);
    }

    .input-title-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 6px;
    }

    .step-number {
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 9px;
        background: var(--teal-soft);
        color: var(--teal);
        font-size: 12px;
        font-weight: 800;
    }

    .input-title {
        color: var(--ink);
        font-size: 16px;
        font-weight: 750;
    }

    .input-hint {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.55;
        margin: 0 0 12px 38px;
    }

    [data-testid="stTextArea"] label {
        color: var(--ink) !important;
        font-size: 13px !important;
        font-weight: 650 !important;
    }

    [data-testid="stTextArea"] textarea {
        background: #FBFCFE !important;
        color: #18324D !important;
        border: 1px solid #CAD6E3 !important;
        border-radius: 11px !important;
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 15px !important;
        line-height: 1.65 !important;
        padding: 13px 14px !important;
        min-height: 178px !important;
        caret-color: var(--teal) !important;
    }

    [data-testid="stTextArea"] textarea:focus {
        border: 1.5px solid var(--teal) !important;
        box-shadow: 0 0 0 3px rgba(8,126,131,0.11) !important;
    }

    [data-testid="stTextArea"] textarea::placeholder {
        color: #8392A5 !important;
        opacity: 1;
    }

    .sequence-counter {
        font-size: 11px;
        color: var(--muted);
        margin-top: 5px;
    }

    .sequence-counter strong {
        color: var(--ink);
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 11px !important;
        min-height: 44px !important;
        font-size: 13px !important;
        font-weight: 750 !important;
        transition: all 0.15s ease;
    }

    div.stButton > button[kind="primary"] {
        background: var(--teal) !important;
        border: 1px solid var(--teal) !important;
        color: #FFFFFF !important;
        box-shadow: 0 5px 12px rgba(8,126,131,0.14);
    }

    div.stButton > button[kind="primary"]:hover {
        background: #06696D !important;
        border-color: #06696D !important;
        transform: translateY(-1px);
    }

    div.stButton > button[kind="secondary"],
    div.stDownloadButton > button {
        background: #FFFFFF !important;
        border: 1px solid #C8D4E1 !important;
        color: #243B55 !important;
    }

    div.stButton > button[kind="secondary"]:hover,
    div.stDownloadButton > button:hover {
        border-color: var(--teal) !important;
        color: var(--teal) !important;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px 17px;
        box-shadow: 0 3px 12px rgba(23,43,77,0.035);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 12px !important;
        font-weight: 650 !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink) !important;
        font-size: 25px !important;
        font-weight: 800 !important;
    }

    .result-panel {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-left: 6px solid var(--green);
        border-radius: 17px;
        padding: 22px 24px;
        box-shadow: 0 5px 18px rgba(23,43,77,0.05);
        margin-top: 8px;
    }

    .result-panel.pathogenic {
        border-left-color: var(--red);
    }

    .result-panel.benign {
        border-left-color: var(--green);
    }

    .result-kicker {
        color: var(--muted);
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .result-title {
        color: var(--ink);
        font-size: clamp(21px, 2vw, 28px);
        line-height: 1.3;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 7px;
    }

    .result-detail {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.6;
    }

    .notice {
        border: 1px solid #E8D5A8;
        background: var(--amber-soft);
        color: #704E17;
        border-radius: 12px;
        padding: 13px 16px;
        font-size: 12px;
        line-height: 1.65;
    }

    .info-strip {
        background: #EAF1F7;
        border: 1px solid #D8E3ED;
        border-radius: 13px;
        padding: 13px 16px;
        color: #38516A;
        font-size: 12px;
        line-height: 1.65;
    }

    .sidebar-stat {
        background: #F3F7FA;
        border: 1px solid #E0E8F0;
        border-radius: 12px;
        padding: 11px 12px;
        margin: 7px 0;
    }

    .sidebar-stat-label {
        color: var(--muted);
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .sidebar-stat-value {
        color: var(--ink);
        font-size: 18px;
        font-weight: 800;
        margin-top: 3px;
    }

    .footer {
        border-top: 1px solid var(--line);
        margin-top: 38px;
        padding-top: 17px;
        color: #74849A;
        font-size: 10px;
        line-height: 1.7;
        text-align: center;
    }

    .small-muted {
        color: var(--muted);
        font-size: 11px;
        line-height: 1.6;
    }

    @media (max-width: 760px) {
        .hero { padding: 25px 22px; border-radius: 17px; }
        .hero-title { font-size: 27px; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------
# Model loading
# ----------------------------
@st.cache_resource(show_spinner="Loading the verified HBB CNN model...")
def load_model(model_path: str):
    """Load and cache the trained Keras model."""
    import tensorflow as tf

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {path}. Place "
            "hbb_proposed_cnn_verified.keras inside the models folder."
        )
    return tf.keras.models.load_model(path)


# ----------------------------
# Sequence utilities
# ----------------------------
def normalize_dna(raw_text: str) -> str:
    """Accept raw DNA or FASTA-style text and return uppercase sequence."""
    if raw_text is None:
        return ""

    sequence_lines = []
    for line in str(raw_text).splitlines():
        line = line.strip()
        if not line or line.startswith(">"):
            continue
        sequence_lines.append("".join(line.split()))

    return "".join(sequence_lines).upper()


def validate_sequence(sequence: str, field_name: str) -> None:
    if not sequence:
        raise ValueError(f"{field_name} DNA sequence is empty.")

    invalid = sorted(set(sequence) - set("ACGT"))
    if invalid:
        raise ValueError(
            f"{field_name} contains unsupported character(s): "
            f"{', '.join(invalid)}. Use only A, C, G and T."
        )

    if len(sequence) != SEQUENCE_LENGTH:
        raise ValueError(
            f"{field_name} must contain exactly {SEQUENCE_LENGTH} bp; "
            f"received {len(sequence)} bp."
        )


def encode_pair(reference: str, mutated: str) -> np.ndarray:
    """Create the same (101, 9) representation used during CNN training."""
    encoded = np.zeros(
        (SEQUENCE_LENGTH, 9),
        dtype=np.float32,
    )

    for position, (ref_base, alt_base) in enumerate(zip(reference, mutated)):
        encoded[position, BASE_INDEX[ref_base]] = 1.0
        encoded[position, 4 + BASE_INDEX[alt_base]] = 1.0
        encoded[position, 8] = float(ref_base != alt_base)

    return encoded


def analyse_variant(reference: str, mutated: str, model) -> dict:
    validate_sequence(reference, "Reference")
    validate_sequence(mutated, "Mutated")

    differing_positions = [
        i
        for i, (ref_base, alt_base) in enumerate(zip(reference, mutated))
        if ref_base != alt_base
    ]

    if len(differing_positions) != 1:
        raise ValueError(
            "This model currently supports exactly one nucleotide substitution "
            f"(SNV). Found {len(differing_positions)} differing position(s)."
        )

    position = differing_positions[0]
    model_input = encode_pair(reference, mutated)[np.newaxis, :, :]

    # One batched inference call. This avoids repeated per-sample predict calls.
    pathogenic_score = float(
        model(model_input, training=False).numpy().reshape(-1)[0]
    )
    benign_score = 1.0 - pathogenic_score
    predicted_label = int(pathogenic_score >= DECISION_THRESHOLD)

    return {
        "position": position + 1,
        "ref": reference[position],
        "alt": mutated[position],
        "change": f"{reference[position]}>{mutated[position]}",
        "pathogenic_score": pathogenic_score,
        "benign_score": benign_score,
        "label": predicted_label,
        "classification": (
            "Beta-Thalassemia-associated Pathogenic"
            if predicted_label == 1
            else "Benign"
        ),
    }


def clear_inputs():
    st.session_state["reference_sequence"] = ""
    st.session_state["mutated_sequence"] = ""
    st.session_state.pop("hbb_result", None)
    st.session_state.pop("hbb_reference", None)
    st.session_state.pop("hbb_mutated", None)


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("## 🧬 HBB Project")
    st.caption("DNA variant analysis prototype")
    st.divider()

    st.markdown("**Project details**")
    st.write("**Target gene:** HBB")
    st.write("**Condition:** Beta-Thalassemia")
    st.write("**Model:** ClinVar-verified 1D-CNN")
    st.write("**Input:** Two 101-bp DNA windows")
    st.write("**Variant type:** One SNV substitution")

    st.divider()
    st.markdown("**Model development dataset**")
    st.markdown(
        '<div class="sidebar-stat">'
        '<div class="sidebar-stat-label">ClinVar-supported records</div>'
        '<div class="sidebar-stat-value">137</div>'
        '</div>'
        '<div class="sidebar-stat">'
        '<div class="sidebar-stat-label">Class distribution</div>'
        '<div class="sidebar-stat-value">20 Benign · 117 Pathogenic</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Held-out evaluation: 38 records from one independent sequence group. "
        "Generalisation remains uncertain."
    )

    st.divider()
    st.markdown("**Input instructions**")
    st.caption(
        "Paste raw DNA or FASTA-style text. Headers, spaces and line breaks "
        "are removed automatically. Both windows must be 101 bp long."
    )

    model_status = "Available" if MODEL_PATH.exists() else "Model file missing"
    st.caption(f"Model file: {model_status}")


# ----------------------------
# Hero header
# ----------------------------
st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">HBB · DNA VARIANT ANALYSIS</div>
        <div class="hero-title">HBB Mutation Detection &amp; Classification</div>
        <p class="hero-description">
            Compare an original DNA window with its mutated counterpart.
            The trained 1D-CNN analyses a single-nucleotide substitution and
            returns an experimental Benign / Pathogenic class prediction.
        </p>
        <div class="hero-tag">RESEARCH PROTOTYPE &nbsp;·&nbsp; 1D-CNN &nbsp;·&nbsp; 101-BP INPUT</div>
    </section>
    """,
    unsafe_allow_html=True,
)

# ----------------------------
# How it works
# ----------------------------
st.markdown('<div class="section-heading">Analyse a DNA variant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">Enter two matching 101-bp DNA windows. '
    'The system checks the single-base difference before running the model.</div>',
    unsafe_allow_html=True,
)

# ----------------------------
# Input panels
# ----------------------------
left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.markdown(
            '<div class="input-title-row"><span class="step-number">01</span>'
            '<span class="input-title">Reference DNA sequence</span></div>'
            '<div class="input-hint">Paste the original / reference 101-bp sequence window.</div>',
            unsafe_allow_html=True,
        )
        reference_input = st.text_area(
            "Reference DNA",
            height=190,
            placeholder="Example format: A C G T ... (101 bases)",
            label_visibility="collapsed",
            key="reference_sequence",
        )
        normalized_reference = normalize_dna(reference_input)
        st.markdown(
            f'<div class="sequence-counter"><strong>{len(normalized_reference)}</strong> / '
            f'{SEQUENCE_LENGTH} bp entered</div>',
            unsafe_allow_html=True,
        )

with right:
    with st.container(border=True):
        st.markdown(
            '<div class="input-title-row"><span class="step-number">02</span>'
            '<span class="input-title">Mutated DNA sequence</span></div>'
            '<div class="input-hint">Paste the corresponding mutated 101-bp sequence window.</div>',
            unsafe_allow_html=True,
        )
        mutated_input = st.text_area(
            "Mutated DNA",
            height=190,
            placeholder="Paste the altered 101-base sequence...",
            label_visibility="collapsed",
            key="mutated_sequence",
        )
        normalized_mutated = normalize_dna(mutated_input)
        st.markdown(
            f'<div class="sequence-counter"><strong>{len(normalized_mutated)}</strong> / '
            f'{SEQUENCE_LENGTH} bp entered</div>',
            unsafe_allow_html=True,
        )

st.write("")
button_col, clear_col, info_col = st.columns([1.55, 0.85, 1.35])

with button_col:
    analyse_clicked = st.button(
        "Analyse DNA Variant",
        type="primary",
        use_container_width=True,
    )

with clear_col:
    st.button(
        "Clear inputs",
        use_container_width=True,
        on_click=clear_inputs,
    )

with info_col:
    st.markdown(
        '<div class="small-muted">Decision threshold: <strong>0.50</strong> '
        '· Supported input: one SNV</div>',
        unsafe_allow_html=True,
    )

# ----------------------------
# Run inference
# ----------------------------
if analyse_clicked:
    try:
        reference = normalize_dna(reference_input)
        mutated = normalize_dna(mutated_input)

        validate_sequence(reference, "Reference")
        validate_sequence(mutated, "Mutated")

        difference_count = sum(
            ref != alt for ref, alt in zip(reference, mutated)
        )

        if difference_count != 1:
            raise ValueError(
                "Exactly one nucleotide substitution is required. "
                f"Your inputs contain {difference_count} differing position(s)."
            )

        with st.spinner("Analysing the DNA sequence pair..."):
            cnn_model = load_model(str(MODEL_PATH))
            prediction_result = analyse_variant(
                reference,
                mutated,
                cnn_model,
            )

        st.session_state["hbb_result"] = prediction_result
        st.session_state["hbb_reference"] = reference
        st.session_state["hbb_mutated"] = mutated

    except Exception as exc:
        st.session_state.pop("hbb_result", None)
        st.error(str(exc))


# ----------------------------
# Prediction results
# ----------------------------
result = st.session_state.get("hbb_result")

if result:
    st.divider()
    st.markdown('<div class="section-heading">Prediction result</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">The following result was generated by the saved '
        'ClinVar-verified 1D-CNN model using the supplied sequence pair.</div>',
        unsafe_allow_html=True,
    )

    result_style = "pathogenic" if result["label"] == 1 else "benign"
    st.markdown(
        f'<div class="result-panel {result_style}">'
        f'<div class="result-kicker">MODEL PREDICTION</div>'
        f'<div class="result-title">{result["classification"]}</div>'
        f'<div class="result-detail">Experimental sequence-classification output · '
        f'decision threshold {DECISION_THRESHOLD:.2f}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Window-relative position", f'{result["position"]} / 101')
    metric2.metric("Nucleotide substitution", result["change"])
    metric3.metric("Pathogenic-class model score", f'{result["pathogenic_score"] * 100:.1f}%')

    score_left, score_right = st.columns(2, gap="large")
    with score_left:
        st.markdown("**Benign-class model score**")
        st.progress(result["benign_score"])
        st.caption(f'{result["benign_score"] * 100:.1f}%')

    with score_right:
        st.markdown("**Pathogenic-class model score**")
        st.progress(result["pathogenic_score"])
        st.caption(f'{result["pathogenic_score"] * 100:.1f}%')

    ref_seq = st.session_state.get("hbb_reference", "")
    mut_seq = st.session_state.get("hbb_mutated", "")
    p = result["position"] - 1
    start = max(0, p - 8)
    end = min(SEQUENCE_LENGTH, p + 9)

    with st.expander("View mutation context in the 101-bp window"):
        st.caption(f"Showing bases {start + 1}–{end}; the altered base is at position {p + 1}.")
        st.code(
            f"Reference: {ref_seq[start:end]}\n"
            f"Mutated:   {mut_seq[start:end]}\n"
            f"{' ' * (11 + (p - start))}^",
            language="text",
        )

    st.markdown(
        '<div class="notice"><strong>Research-use notice:</strong> The mutation position '
        'is relative to the supplied 101-bp sequence window, not a chromosome-wide genomic '
        'coordinate. The displayed scores are model outputs and are not calibrated clinical '
        'probabilities. This prototype is not clinically validated and must not be used for '
        'diagnosis or treatment decisions.</div>',
        unsafe_allow_html=True,
    )

    report_row = {
        "Mutation_Position_1based": result["position"],
        "Reference_Base": result["ref"],
        "Alternate_Base": result["alt"],
        "Mutation_Change": result["change"],
        "Predicted_Label": result["label"],
        "Predicted_Classification": result["classification"],
        "Pathogenic_Model_Score": result["pathogenic_score"],
        "Benign_Model_Score": result["benign_score"],
        "Decision_Threshold": DECISION_THRESHOLD,
    }

    csv_data = pd.DataFrame([report_row]).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download prediction report (CSV)",
        data=csv_data,
        file_name="hbb_variant_prediction.csv",
        mime="text/csv",
    )

# ----------------------------
# Footer
# ----------------------------
st.markdown(
    '<div class="footer">'
    '<strong>HBB Gene-Based Mutation Detection &amp; Classification</strong><br>'
    'Academic research prototype · ClinVar-supported model development · '
    'Not clinically validated · Not for diagnosis'
    '</div>',
    unsafe_allow_html=True,
)
