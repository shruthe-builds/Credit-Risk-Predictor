"""CreditGuard-DR dashboard.  Run from the project root:  streamlit run app/streamlit_app.py
Everything shown here is read from files saved by your own pipeline (reports/results, reports/figures,
models/saved/crrg_gate.joblib). Nothing on these pages is typed in by hand."""
from __future__ import annotations
import json, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from labels import (CATEGORY_LABELS, FORM_ORDER, NUMERIC_RANGES, TYPICAL, feature_name, readable_factors, value_label)

RES, FIG, MODEL = ROOT / "reports" / "results", ROOT / "reports" / "figures", ROOT / "models" / "saved" / "crrg_gate.joblib"
HISTORY = ROOT / "reports" / "assessment_history.csv"

st.set_page_config(page_title="CreditGuard-DR", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1200px}
.decision{border-radius:12px;padding:18px 22px;margin:8px 0 14px 0;border:1px solid rgba(128,128,128,.35)}
.decision h2{margin:0 0 4px 0}
.ok{background:rgba(34,139,84,.12)} .no{background:rgba(200,60,60,.12)}
.refer{background:rgba(220,160,20,.14)} .stop{background:rgba(120,120,140,.18)}
.note{border-left:4px solid #888;padding:6px 14px;margin:10px 0;background:rgba(128,128,128,.08)}
</style>""", unsafe_allow_html=True)

ACTION_TEXT = {
    "AUTOMATE_APPROVE": ("Automate: approve", "ok", "The model is confident and the data looks reliable. Low predicted risk."),
    "AUTOMATE_REJECT": ("Automate: decline", "no", "The model is confident and the data looks reliable. High predicted risk."),
    "REFER_FOR_REVIEW": ("Refer for human review", "refer", "The prediction is not reliable enough to automate. A person should decide."),
    "INSUFFICIENT_EVIDENCE": ("Insufficient evidence", "stop", "The input looks invalid or unlike the training data, so no automatic decision is made."),
}


# ---------- loaders ----------
@st.cache_data
def read_csv(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def read_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_resource
def load_gate():
    if not MODEL.exists():
        return None
    return joblib.load(MODEL)


def show_fig(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure {name} not found. Run the experiment script first.")


def need(df, what):
    if df is None:
        st.warning(f"{what} not found. Run the matching script (phase7_explanations.py or stepD_gate_experiments.py) first.")
        return False
    return True


# ---------- pages ----------
def page_overview():
    st.title("CreditGuard-DR")
    st.caption("Reliability-aware credit risk prediction: the system decides when a prediction can be trusted and when a person should look.")
    s = read_json("stepD_summary.json")
    if s is None:
        st.warning("Run `python scripts\\stepD_gate_experiments.py` first.")
        return
    t = s["test_operating_point"]
    c = st.columns(4)
    c[0].metric("Automated", f"{t['coverage_crrg']:.0%}", help="Share of test customers decided without a person.")
    c[1].metric("Error if all automated", f"{t['error_if_everything_automated']:.1%}")
    c[2].metric("Error among automated", f"{t['error_among_automated_crrg']:.1%}")
    c[3].metric("Error among the rest", f"{t['error_among_not_automated_crrg']:.1%}",
                help="Cases the gate sent to a person or held back.")
    c = st.columns(4)
    c[0].metric("Referred for review", f"{t['referral_rate']:.1%}")
    c[1].metric("Insufficient evidence", f"{t['insufficient_evidence_rate']:.1%}")
    c[2].metric("Auto-approved bad rate", f"{t['bad_rate_among_auto_approved']:.1%}",
                help="Among auto-approved customers, the share who are actually high risk.")
    c[3].metric("Decision threshold", f"{s['decision_threshold']:.2f}", help="Chosen on development data only.")
    d = read_csv("stepD_test_decisions.csv")
    if d is not None:
        st.subheader("What the gate did with the test customers")
        st.bar_chart(d["action"].value_counts())
    st.markdown(f"""<div class="note"><b>How to read this honestly.</b> Numbers come from {s['n_test']} held-out test customers,
evaluated once after the gate was saved. With so few customers the results carry real uncertainty.
The Ablation page shows which parts of the gate actually help.</div>""", unsafe_allow_html=True)


@st.cache_data
def load_reference():
    """The real dataset, if present, used for example customers and for 'how common is this answer'."""
    try:
        from src.data.load_data import load_german_credit
        for name in ["german.data", "german.csv"]:
            p = ROOT / "data" / "raw" / name
            if p.exists():
                X, y = load_german_credit(p)
                return X, y
    except Exception:
        pass
    return None, None


def _fill_form(values):
    for f, v in values.items():
        st.session_state[f"f_{f}"] = v


def _typical():
    _fill_form({**{f: NUMERIC_RANGES[f][2] for f in NUMERIC_RANGES}, **TYPICAL})


def _load_example(ref):
    i = int(st.session_state.get("example_idx", 0))
    row = ref.iloc[i]
    _fill_form({f: (int(row[f]) if f in NUMERIC_RANGES else str(row[f])) for f in list(NUMERIC_RANGES) + list(CATEGORY_LABELS)})


def explain_data_flag(gate, X, ref):
    d = gate.scorer.score(X).iloc[0]
    lines = []
    if d["n_unseen_categories"] > 0:
        lines.append("A category was used that the model never saw in training.")
    if d["n_range_violations"] > 0:
        lines.append("A number is far outside the range seen in training.")
    if d["n_missing"] > 0:
        lines.append("Some fields are missing.")
    if d["data_flag"] == "OOD":
        lines.append(f"This combination of answers is more unusual than {gate.scorer.ood_quantile:.0%} of training customers "
                     f"(unusualness percentile {d['ood_pct']:.3f}).")
        if ref is not None:
            rare = []
            for f in CATEGORY_LABELS:
                share = float((ref[f].astype(str) == str(X.iloc[0][f])).mean())
                if share < 0.10:
                    rare.append(f"{feature_name(f)} = {value_label(f, X.iloc[0][f])} ({share:.0%} of customers)")
            if rare:
                lines.append("Rare answers in this form: " + "; ".join(rare) + ". Several rare answers together make a profile the model has barely seen.")
    return lines


def page_assess():
    st.title("Assess a customer")
    gate = load_gate()
    if gate is None:
        st.warning("Gate not found. Run `python scripts\\stepD_gate_experiments.py` first.")
        return
    ref, ref_y = load_reference()
    for f, (lo, hi, dv) in NUMERIC_RANGES.items():
        st.session_state.setdefault(f"f_{f}", dv)
    for f in CATEGORY_LABELS:
        st.session_state.setdefault(f"f_{f}", TYPICAL[f])
    c = st.columns([1.2, 1.4, 1.2, 2])
    c[0].button("Reset to typical customer", on_click=_typical)
    if ref is not None:
        c[1].number_input("Real customer # from the dataset", 0, len(ref) - 1, 0, key="example_idx")
        c[2].button("Load this customer", on_click=_load_example, args=(ref,))
        c[3].caption("The form starts from the most common answers. Unusual combinations of answers can be flagged as "
                     "'insufficient evidence' on purpose.")
    vals = {}
    with st.form("assess"):
        for title, fields in FORM_ORDER:
            st.subheader(title)
            cols = st.columns(3)
            for i, f in enumerate(fields):
                with cols[i % 3]:
                    if f in NUMERIC_RANGES:
                        lo, hi, dv = NUMERIC_RANGES[f]
                        vals[f] = st.number_input(feature_name(f), min_value=lo, max_value=hi, step=1, key=f"f_{f}")
                    else:
                        vals[f] = st.selectbox(feature_name(f), list(CATEGORY_LABELS[f]), key=f"f_{f}",
                                               format_func=lambda c, f=f: value_label(f, c))
        go = st.form_submit_button("Assess", type="primary")
    if not go:
        return
    X = pd.DataFrame([vals])[list(gate.numeric_cols) + list(gate.categorical_cols)]
    for c in gate.categorical_cols:
        X[c] = X[c].astype(str)
    with st.spinner("Scoring and checking reliability..."):
        r = gate.assess(X).iloc[0]
    title, css, why = ACTION_TEXT[r["action"]]
    st.markdown(f'<div class="decision {css}"><h2>{title}</h2>{why}</div>', unsafe_allow_html=True)
    if r["data_flag"] != "OK":
        for line in explain_data_flag(gate, X, ref):
            st.write("- " + line)
        st.caption("The probability below is shown for information only. It is not used for an automatic decision.")
    c = st.columns(4)
    c[0].metric("Probability of high risk", f"{r['p_final']:.1%}")
    c[1].metric("Predicted risk", r["predicted_risk"])
    c[2].metric("Reliability score", f"{r['reliability']:.2f}", help=f"Automation needs at least {gate.tau:.2f}.")
    c[3].metric("Data check", str(r["data_flag"]))
    st.subheader("Why the model says this")
    rows = readable_factors(r.get("top_factors", ""))
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown('<div class="note">These are the features that pushed this prediction most (SHAP). '
                'They describe how the model behaves, not what causes default.</div>', unsafe_allow_html=True)
    with st.expander("All reliability signals"):
        sig = {k: r[k] for k in ["confidence", "prob_std", "prob_range", "data_reliability", "stability_score"] if k in r.index}
        st.dataframe(pd.DataFrame({"signal": list(sig), "value": [round(float(v), 4) for v in sig.values()]}),
                     hide_index=True)
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **vals, "p_high_risk": round(float(r["p_final"]), 4),
           "reliability": round(float(r["reliability"]), 4), "data_flag": r["data_flag"], "action": r["action"]}
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(HISTORY, mode="a", header=not HISTORY.exists(), index=False)
    st.caption("Saved to the History page.")


def page_explanation():
    st.title("Explanation")
    g = read_csv("phase7_global_importance.csv")
    if need(g, "Global importance"):
        g = g.copy()
        g["feature"] = g["feature"].map(feature_name)
        st.subheader("Which fields matter most overall")
        st.bar_chart(g.set_index("feature")["mean_abs_shap"].head(12))
        st.caption("Mean absolute SHAP value per original field (LightGBM base model). Importance is not causation.")
    d = read_csv("stepD_test_decisions.csv")
    if d is not None:
        st.subheader("Example test customers")
        k = st.slider("Customer", 0, len(d) - 1, 0)
        r = d.iloc[k]
        st.write(f"True outcome: **{'high risk' if r['y_true'] == 1 else 'low risk'}** | "
                 f"Predicted: **{r['predicted_risk']}** ({r['p_final']:.1%}) | Action: **{r['action']}**")
        st.dataframe(pd.DataFrame(readable_factors(r["top_factors"])), hide_index=True, width="stretch")
    st.subheader("Is the explanation stable?")
    st.write("We nudge the inputs slightly and check whether the top factors stay the same.")
    s = read_json("phase7_stability_summary.json")
    if s:
        st.json(s, expanded=False)
    show_fig("phase7_stability_hist.png")


def page_reliability():
    st.title("Reliability")
    st.write("A prediction is only automated when it passes the Credit Risk Reliability Gate.")
    st.markdown("""
| Signal | Question it answers |
|---|---|
| Confidence | How far is the probability from the decision threshold? |
| Disagreement | Do the base models (LogReg, RF, XGBoost, LightGBM) agree? |
| Data reliability | Are the inputs valid and similar to the training data? |
| Explanation stability | Do the top factors survive small input changes? |
""")
    s = read_json("stepD_summary.json")
    if s:
        w = pd.Series(s["learned_weights_standardised_negative_is_helpful"], name="weight")
        st.subheader("Learned weights")
        st.bar_chart(w)
        st.caption("Negative weight means a higher signal lowers the chance of error. Disagreement and range are strongly "
                   "correlated, so their weights partly cancel. A positive stability weight is the wrong direction, "
                   "which suggests this signal adds little here.")
    st.subheader("Stress test: corrupted inputs")
    st.write("We damage the test inputs and check how many cases are still automated.")
    st_df = read_csv("stepD_stress_test.csv")
    if st_df is not None:
        st.dataframe(st_df, hide_index=True, width="stretch")
    show_fig("stepD_stress_test.png")
    st.markdown('<div class="note">Corrupted inputs are caught mostly by the rule-based validity checks. '
                'Plausible-looking but shuffled records still get through.</div>', unsafe_allow_html=True)


def page_models():
    st.title("Model comparison")
    e = read_csv("stepD_dev_engines.csv")
    if not need(e, "Engine table"):
        return
    st.caption("Out-of-fold results on the 800 development customers. The test set is not used here.")
    st.dataframe(e, hide_index=True, width="stretch")
    st.subheader("ROC-AUC (higher is better)")
    st.bar_chart(e.set_index("model")["roc_auc"])
    st.subheader("Brier score (lower is better)")
    st.bar_chart(e.set_index("model")["brier"])
    st.markdown('<div class="note">The stacking ensemble has the best ROC-AUC and Brier score, but the margin over the best single '
                'model is small. Its error rate looks higher only because its threshold was tuned for balanced accuracy.</div>',
                unsafe_allow_html=True)


def page_coverage():
    st.title("Automation vs error")
    st.write("Automate fewer cases and the automated ones should get more accurate. Move the slider to see it on the test set.")
    d = read_csv("stepD_test_decisions.csv")
    if not need(d, "Test decisions"):
        return
    ok = d[d["data_flag"] == "OK"].copy()
    ok["wrong"] = ((ok["predicted_risk"] == "HIGH").astype(int) != ok["y_true"]).astype(int)
    ok = ok.sort_values("reliability", ascending=False).reset_index(drop=True)
    cov = st.slider("Share of valid customers to automate", 0.3, 1.0, 0.8, 0.05)
    n = max(1, int(round(cov * len(ok))))
    a, rest = ok.iloc[:n], ok.iloc[n:]
    c = st.columns(3)
    c[0].metric("Error among automated", f"{a['wrong'].mean():.1%}")
    c[1].metric("Error among the rest", f"{rest['wrong'].mean():.1%}" if len(rest) else "n/a")
    c[2].metric("Error if all automated", f"{ok['wrong'].mean():.1%}")
    curve = pd.DataFrame({"coverage": [(i + 1) / len(ok) for i in range(len(ok))],
                          "error": ok["wrong"].expanding().mean()}).set_index("coverage")
    st.line_chart(curve)
    show_fig("stepD_coverage_vs_error.png")


def page_ablation():
    st.title("Ablation")
    st.write("Does each reliability signal earn its place? Each variant is compared with confidence alone.")
    for title, name in [("Development (out-of-fold, 800 customers)", "stepD_dev_ablation.csv"),
                        ("Test (200 customers, evaluated once)", "stepD_test_ablation.csv")]:
        df = read_csv(name)
        if df is not None:
            st.subheader(title)
            st.dataframe(df, hide_index=True, width="stretch")
    st.markdown("""<div class="note"><b>Plain reading.</b> Confidence alone ranks errors about as well as the full gate.
The extra signals show no consistent gain across development and test; any small test-only gain is borderline and within noise
for 200 customers. Their value on this dataset is mainly in the stress test: they catch invalid or unfamiliar inputs.
AURC is lower-is-better.</div>""", unsafe_allow_html=True)


def page_history():
    st.title("History")
    if not HISTORY.exists():
        st.info("No assessments yet. Use the Assess page.")
        return
    h = pd.read_csv(HISTORY)
    st.dataframe(h.iloc[::-1], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", h.to_csv(index=False), "assessment_history.csv")
    if c2.button("Clear history"):
        HISTORY.unlink()
        st.rerun()


PAGES = {"Overview": page_overview, "Assess a customer": page_assess, "Explanation": page_explanation,
         "Reliability": page_reliability, "Model comparison": page_models, "Automation vs error": page_coverage,
         "Ablation": page_ablation, "History": page_history}
st.sidebar.title("🛡️ CreditGuard-DR")
choice = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
st.sidebar.caption("German Credit (Statlog), 1000 customers. Research prototype, not a lending system.")
PAGES[choice]()
