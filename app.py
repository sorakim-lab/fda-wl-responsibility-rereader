"""
FDA Warning Letter Responsibility Re-Reader
Sora Kim · Regulatory HCI · 2026

A decision-support tool for GMP practitioners reading FDA Warning Letters.
Disaggregates "Firm-only" attribution into linguistic signal across
Firm / Individual / System layers — surfacing infrastructure failures
that FDA's enforcement logic collapses into firm responsibility.
"""

import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------------------------
# Page setup
# -------------------------------------------------------------------
st.set_page_config(
    page_title="FDA WL Responsibility Re-Reader",
    page_icon="⚖️",
    layout="wide",
)

# -------------------------------------------------------------------
# Load data and model (cached for speed)
# -------------------------------------------------------------------
@st.cache_data
def load_predictions():
    return pd.read_csv("fda_predictions.csv")


@st.cache_resource
def load_model():
    model = joblib.load("fda_responsibility_model.pkl")
    vectorizer = joblib.load("fda_responsibility_vectorizer.pkl")
    return model, vectorizer


df = load_predictions()
model, vectorizer = load_model()

# -------------------------------------------------------------------
# Header
# -------------------------------------------------------------------
st.title("⚖️ FDA Warning Letter Responsibility Re-Reader")
st.caption(
    "A decision-support tool for reading FDA violations beyond firm-convergence logic. "
    f"Corpus: {len(df)} violations · Model: TF-IDF + Logistic Regression (LOO-CV F1 = 0.725)."
)

st.markdown("---")

# -------------------------------------------------------------------
# Sidebar — violation selector
# -------------------------------------------------------------------
st.sidebar.header("Select a violation")

# Filter by Warning Letter (group)
case_ids = sorted(df["CaseID"].unique())
selected_case = st.sidebar.selectbox("Warning Letter", case_ids)

case_df = df[df["CaseID"] == selected_case].reset_index(drop=True)

# Filter by violation within that letter
violation_options = [
    f"{row['ViolationID']} — {str(row['ViolationText'])[:60]}..."
    for _, row in case_df.iterrows()
]
selected_idx = st.sidebar.radio(
    "Violation",
    range(len(violation_options)),
    format_func=lambda i: violation_options[i],
)

selected = case_df.iloc[selected_idx]

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Disagreement rate:** 32.5% of FDA labels are reassigned by the model.\n\n"
    f"**Mean confidence:** 0.48 — only 1.9% of violations exceed 0.6. "
    f"All model output is linguistic *signal*, not adjudication."
)

# -------------------------------------------------------------------
# Main panel — violation text
# -------------------------------------------------------------------
st.markdown("##### Violation text")
st.markdown(
    f"<div style='background:#F5F5F5;padding:14px;border-radius:6px;"
    f"font-size:15px;line-height:1.5;'>{selected['ViolationText']}</div>",
    unsafe_allow_html=True,
)

st.caption(
    f"`{selected['CaseID']} · {selected['ViolationID']}`  "
    f"·  21 CFR `{selected['CFR']}`"
)

st.markdown("")

# -------------------------------------------------------------------
# Two label cards — FDA vs Model
# -------------------------------------------------------------------
col_fda, col_model = st.columns(2)

with col_fda:
    st.markdown(
        f"""
        <div style='background:#F5F5F5;padding:14px;border-radius:6px;'>
            <div style='font-size:11px;color:#888;font-family:monospace;
                        letter-spacing:0.05em;'>FDA OFFICIAL LABEL</div>
            <div style='font-size:20px;font-weight:500;margin-top:6px;'>
                {selected['ResponsibilitySubject']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Color the model card based on agreement
agree = selected["ResponsibilitySubject"] == selected["predicted_label"]
model_bg = "#F5F5F5" if agree else "#FAEEDA"
model_color = "#111" if agree else "#412402"
model_label_color = "#888" if agree else "#854F0B"

with col_model:
    st.markdown(
        f"""
        <div style='background:{model_bg};padding:14px;border-radius:6px;'>
            <div style='font-size:11px;color:{model_label_color};font-family:monospace;
                        letter-spacing:0.05em;'>MODEL READING</div>
            <div style='font-size:20px;font-weight:500;margin-top:6px;color:{model_color};'>
                {selected['predicted_label']} ({selected['confidence']*100:.0f}% conf.)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# -------------------------------------------------------------------
# Signal distribution bars
# -------------------------------------------------------------------
st.markdown("##### Responsibility signal distribution")

probs = {
    "Firm": selected["prob_Firm"],
    "Individual": selected["prob_Individual"],
    "System": selected["prob_System"],
}
top_class = max(probs, key=probs.get)

bar_colors = {
    "Firm": "#888780",
    "Individual": "#B4B2A9",
    "System": "#EF9F27",
}

for cls, p in probs.items():
    is_top = cls == top_class
    weight = "500" if is_top else "400"
    color = "#854F0B" if (is_top and not agree) else "#444"
    st.markdown(
        f"""
        <div style='margin-bottom:10px;'>
            <div style='display:flex;justify-content:space-between;
                        font-size:13px;margin-bottom:3px;'>
                <span style='font-weight:{weight};color:{color};'>{cls}</span>
                <span style='font-family:monospace;color:{color};
                             font-weight:{weight};'>{p*100:.0f}%</span>
            </div>
            <div style='background:#F0F0F0;border-radius:4px;
                        height:18px;overflow:hidden;'>
                <div style='background:{bar_colors[cls]};
                            height:100%;width:{p*100}%;'></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# -------------------------------------------------------------------
# Reassignment suggestion
# -------------------------------------------------------------------
if not agree:
    suggestion_msg = {
        "Firm→System": (
            "FDA labeled this <strong>Firm</strong>, but linguistic signal points to <strong>System</strong>. "
            "When drafting CAPA, name the infrastructure (equipment, software, water/HVAC system) — "
            "don't collapse it into 'firm responsibility.'"
        ),
        "Firm→Individual": (
            "FDA labeled this <strong>Firm</strong>, but linguistic signal points to <strong>Individual</strong>. "
            "Consider whether this represents a personnel-level deviation rather than a systemic gap. "
            "Note: this is the rarest reassignment in the corpus."
        ),
        "QualityControlUnit→System": (
            "FDA labeled this <strong>QualityControlUnit</strong>, but linguistic signal points to <strong>System</strong>. "
            "The wording emphasizes infrastructure rather than QU oversight."
        ),
    }
    key = f"{selected['ResponsibilitySubject']}→{selected['predicted_label']}"
    msg = suggestion_msg.get(
        key,
        f"FDA labeled this <strong>{selected['ResponsibilitySubject']}</strong>, "
        f"but linguistic signal points to <strong>{selected['predicted_label']}</strong>. "
        f"Review the wording carefully before accepting either reading.",
    )

    st.markdown(
        f"""
        <div style='background:#FAEEDA;border-left:3px solid #BA7517;
                    border-radius:0 6px 6px 0;padding:12px 14px;'>
            <div style='font-size:11px;font-family:monospace;color:#854F0B;
                        margin-bottom:5px;letter-spacing:0.05em;'>
                REASSIGNMENT SUGGESTION
            </div>
            <div style='font-size:14px;color:#412402;line-height:1.55;'>
                {msg}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div style='background:#EAF3DE;border-left:3px solid #639922;
                    border-radius:0 6px 6px 0;padding:12px 14px;'>
            <div style='font-size:11px;font-family:monospace;color:#3B6D11;
                        margin-bottom:5px;letter-spacing:0.05em;'>
                LABELS AGREE
            </div>
            <div style='font-size:14px;color:#173404;line-height:1.55;'>
                FDA's label and the model's reading converge on
                <strong>{selected['predicted_label']}</strong>. No reassignment needed.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# -------------------------------------------------------------------
# Confidence warning
# -------------------------------------------------------------------
conf = selected["confidence"]
if conf < 0.5:
    conf_label = "LOW"
    conf_msg = (
        f"Model confidence {conf:.2f} is below 0.5. The model is essentially "
        f"undecided. Read this output as an *invitation to look again*, "
        f"not as a classification."
    )
elif conf < 0.6:
    conf_label = "MEDIUM"
    conf_msg = (
        f"Model confidence {conf:.2f}. Only 1.9% of violations exceed 0.6 — "
        f"this is in the typical range for FDA WL text. Use as suggestion, not answer."
    )
else:
    conf_label = "HIGHER"
    conf_msg = (
        f"Model confidence {conf:.2f} — above the 0.6 mark that only 1.9% "
        f"of violations reach. Linguistic signal is unusually clear here."
    )

st.markdown(
    f"""
    <div style='background:#FAEEDA;padding:10px 14px;border-radius:6px;
                margin-top:10px;'>
        <div style='font-size:11px;font-family:monospace;color:#854F0B;
                    letter-spacing:0.05em;margin-bottom:4px;'>
            ⚠ MODEL CONFIDENCE: {conf_label}
        </div>
        <div style='font-size:13px;color:#412402;line-height:1.5;'>{conf_msg}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# Footer
# -------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Sora Kim · Regulatory HCI · 2026  ·  "
    "Companion to the Responsibility as Multi-Layer Signal framework. "
    "Model trained on 45 manually annotated GMP violations; "
    "predicts linguistic signal, not legal adjudication."
)
