"""
Student Academic Performance Calculator — Practical ANN Prediction App.

Interactive Streamlit application for single-student grade prediction,
what-if scenario analysis, batch CSV scoring, and live test-set exploration.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from src.data_loader import load_raw_dataset
from src.predict import load_artifacts, predict_student_grade
from src.preprocessing import get_feature_schema, prepare_and_split_data
from src.utils import load_json

st.set_page_config(
    page_title="Student Academic Performance Calculator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern, clean dashboard styling
st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            font-size: 0.98rem;
            color: #CBD5E1;
            margin: 0;
        }
        .status-pass {
            background-color: #ECFDF5;
            border-left: 5px solid #10B981;
            padding: 0.9rem 1.1rem;
            border-radius: 8px;
            color: #065F46;
            font-weight: 600;
        }
        .status-warn {
            background-color: #FEF2F2;
            border-left: 5px solid #EF4444;
            padding: 0.9rem 1.1rem;
            border-radius: 8px;
            color: #991B1B;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Human-readable mappings for UI clarity (mapped back to raw dataset codes on inference)
SCHOOL_MAP = {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"}
SEX_MAP = {"F": "Female (F)", "M": "Male (M)"}
ADDRESS_MAP = {"U": "Urban (U)", "R": "Rural (R)"}
FAMSIZE_MAP = {"GT3": "Greater than 3 (GT3)", "LE3": "3 or fewer (LE3)"}
PSTATUS_MAP = {"T": "Living Together (T)", "A": "Living Apart (A)"}
EDU_MAP = {
    0: "0 - None",
    1: "1 - Primary (4th grade)",
    2: "2 - Middle (5th-9th grade)",
    3: "3 - Secondary",
    4: "4 - Higher Education",
}
STUDY_MAP = {
    1: "1 - < 2 hours / week",
    2: "2 - 2 to 5 hours / week",
    3: "3 - 5 to 10 hours / week",
    4: "4 - > 10 hours / week",
}
TRAVEL_MAP = {
    1: "1 - < 15 min",
    2: "2 - 15 to 30 min",
    3: "3 - 30 min to 1 hour",
    4: "4 - > 1 hour",
}
SCALE_1_5 = {
    1: "1 - Very Low",
    2: "2 - Low",
    3: "3 - Moderate",
    4: "4 - High",
    5: "5 - Very High",
}


@st.cache_resource(show_spinner="Loading ANN model and preprocessor...")
def cached_load_artifacts():
    return load_artifacts()


@st.cache_data(show_spinner=False)
def cached_load_dataset() -> pd.DataFrame:
    return load_raw_dataset()


@st.cache_data(show_spinner=False)
def cached_prepared_test():
    df = cached_load_dataset()
    prep = prepare_and_split_data(df, save_preprocessor=False)
    return prep.X_test_raw, prep.y_test


@st.cache_data(show_spinner=False)
def cached_load_json(path_str: str) -> dict[str, Any]:
    return load_json(Path(path_str))


@st.cache_data(show_spinner=False)
def cached_load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def get_default_profile(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a clean baseline student profile using dataset medians/defaults."""
    return {
        "school": "GP",
        "sex": "F",
        "age": schema["numerical"]["age"]["median"],
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": schema["numerical"]["Medu"]["median"],
        "Fedu": schema["numerical"]["Fedu"]["median"],
        "Mjob": "other",
        "Fjob": "other",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 2,
        "health": 4,
        "absences": 2,
    }


def get_grade_band(grade: float, threshold: float) -> str:
    if grade >= 16.0:
        return "Excellent"
    if grade >= 14.0:
        return "Good"
    if grade >= threshold:
        return "Satisfactory"
    return "Needs Support"


def render_grade_gauge(pred_grade: float, threshold: float, dataset_mean: float = 11.91) -> plt.Figure:
    """Create a sleek horizontal gauge bar for the 0-20 grade scale."""
    fig, ax = plt.subplots(figsize=(8.5, 1.85))
    ax.axvspan(0, threshold, color="#FEE2E2", alpha=0.85, label=f"Support Zone (< {threshold:.1f})")
    ax.axvspan(threshold, 20, color="#DCFCE7", alpha=0.85, label=f"On-Track Zone (>= {threshold:.1f})")
    ax.barh([0], [pred_grade], height=0.45, color="#1D4ED8", zorder=3)
    ax.axvline(threshold, color="#DC2626", linestyle="--", linewidth=1.8, zorder=4)
    ax.axvline(dataset_mean, color="#475569", linestyle=":", linewidth=1.5, zorder=4, label=f"Dataset Avg ({dataset_mean:.1f})")
    ax.scatter([pred_grade], [0], color="#FFFFFF", edgecolor="#1E3A8A", s=90, linewidth=2.5, zorder=5)
    ax.text(
        min(pred_grade + 0.35, 18.2),
        0,
        f"{pred_grade:.2f} / 20",
        va="center",
        fontweight="bold",
        fontsize=10.5,
        color="#0F172A",
        zorder=6,
    )
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("Final Grade Scale (G3: 0 - 20)")
    ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig


def render_predictor_tab(support_threshold: float) -> None:
    try:
        model, preprocessor, metadata = cached_load_artifacts()
        df_raw = cached_load_dataset()
        schema = get_feature_schema(df_raw)
        X_test_raw, y_test = cached_prepared_test()
    except Exception as exc:
        st.error(f"Failed to load model or dataset artifacts: {exc}")
        return

    expected_features = metadata.get("input_feature_names", schema["input_columns"])

    if "student_profile" not in st.session_state:
        st.session_state["student_profile"] = get_default_profile(schema)
        st.session_state["actual_test_grade"] = None

    # Quick Preset Bar
    st.markdown("#### Quick Student Profiles")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    if p_col1.button("High-Performing Student", use_container_width=True):
        prof = get_default_profile(schema)
        prof.update({"studytime": 4, "failures": 0, "absences": 0, "higher": "yes", "Medu": 4, "Fedu": 4, "Dalc": 1, "Walc": 1})
        st.session_state["student_profile"] = prof
        st.session_state["actual_test_grade"] = None
    if p_col2.button("Average Student", use_container_width=True):
        st.session_state["student_profile"] = get_default_profile(schema)
        st.session_state["actual_test_grade"] = None
    if p_col3.button("At-Risk Student", use_container_width=True):
        prof = get_default_profile(schema)
        prof.update({"studytime": 1, "failures": 2, "absences": 18, "higher": "no", "schoolsup": "no", "Dalc": 3, "Walc": 4})
        st.session_state["student_profile"] = prof
        st.session_state["actual_test_grade"] = None
    if p_col4.button("Random Test Student", use_container_width=True):
        idx = int(np.random.randint(0, len(X_test_raw)))
        st.session_state["student_profile"] = X_test_raw.iloc[idx].to_dict()
        st.session_state["actual_test_grade"] = float(y_test[idx])

    cur = st.session_state["student_profile"]
    if st.session_state.get("actual_test_grade") is not None:
        st.info(f"Loaded real test-set student (Actual G3 = **{st.session_state['actual_test_grade']:.1f} / 20**). Click **Predict Final Grade** below to compare.")

    with st.form("student_input_form"):
        tab_demo, tab_acad, tab_life = st.tabs([
            "1. Student & Family",
            "2. Study & Academics",
            "3. Attendance & Lifestyle",
        ])

        with tab_demo:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                school = st.selectbox("School", schema["categorical"]["school"], index=schema["categorical"]["school"].index(cur["school"]), format_func=lambda x: SCHOOL_MAP.get(x, x))
                sex = st.selectbox("Sex", schema["categorical"]["sex"], index=schema["categorical"]["sex"].index(cur["sex"]), format_func=lambda x: SEX_MAP.get(x, x))
                age = st.number_input("Age", min_value=15, max_value=25, value=int(cur["age"]), step=1)
                address = st.selectbox("Home Address", schema["categorical"]["address"], index=schema["categorical"]["address"].index(cur["address"]), format_func=lambda x: ADDRESS_MAP.get(x, x))
            with c2:
                famsize = st.selectbox("Family Size", schema["categorical"]["famsize"], index=schema["categorical"]["famsize"].index(cur["famsize"]), format_func=lambda x: FAMSIZE_MAP.get(x, x))
                Pstatus = st.selectbox("Parent Status", schema["categorical"]["Pstatus"], index=schema["categorical"]["Pstatus"].index(cur["Pstatus"]), format_func=lambda x: PSTATUS_MAP.get(x, x))
                Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4], index=int(cur["Medu"]), format_func=lambda x: EDU_MAP[x])
                Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4], index=int(cur["Fedu"]), format_func=lambda x: EDU_MAP[x])
            with c3:
                Mjob = st.selectbox("Mother's Job", schema["categorical"]["Mjob"], index=schema["categorical"]["Mjob"].index(cur["Mjob"]))
                Fjob = st.selectbox("Father's Job", schema["categorical"]["Fjob"], index=schema["categorical"]["Fjob"].index(cur["Fjob"]))
                guardian = st.selectbox("Guardian", schema["categorical"]["guardian"], index=schema["categorical"]["guardian"].index(cur["guardian"]))
                reason = st.selectbox("School Choice Reason", schema["categorical"]["reason"], index=schema["categorical"]["reason"].index(cur["reason"]))
            with c4:
                famrel = st.selectbox("Family Relationship", [1, 2, 3, 4, 5], index=int(cur["famrel"]) - 1, format_func=lambda x: SCALE_1_5[x])
                famsup = st.selectbox("Family Educational Support", schema["categorical"]["famsup"], index=schema["categorical"]["famsup"].index(cur["famsup"]))
                nursery = st.selectbox("Attended Nursery", schema["categorical"]["nursery"], index=schema["categorical"]["nursery"].index(cur["nursery"]))
                internet = st.selectbox("Internet at Home", schema["categorical"]["internet"], index=schema["categorical"]["internet"].index(cur["internet"]))

        with tab_acad:
            c5, c6, c7 = st.columns(3)
            with c5:
                studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4], index=int(cur["studytime"]) - 1, format_func=lambda x: STUDY_MAP[x])
                failures = st.number_input("Past Class Failures (0-4)", min_value=0, max_value=4, value=int(cur["failures"]), step=1)
                traveltime = st.selectbox("Home-to-School Travel Time", [1, 2, 3, 4], index=int(cur["traveltime"]) - 1, format_func=lambda x: TRAVEL_MAP[x])
            with c6:
                higher = st.selectbox("Plans Higher Education", schema["categorical"]["higher"], index=schema["categorical"]["higher"].index(cur["higher"]))
                schoolsup = st.selectbox("Extra School Support", schema["categorical"]["schoolsup"], index=schema["categorical"]["schoolsup"].index(cur["schoolsup"]))
            with c7:
                paid = st.selectbox("Extra Paid Classes", schema["categorical"]["paid"], index=schema["categorical"]["paid"].index(cur["paid"]))
                activities = st.selectbox("Extracurricular Activities", schema["categorical"]["activities"], index=schema["categorical"]["activities"].index(cur["activities"]))

        with tab_life:
            c8, c9, c10 = st.columns(3)
            with c8:
                absences = st.number_input("School Absences (0-93)", min_value=0, max_value=93, value=int(cur["absences"]), step=1)
                health = st.selectbox("Health Status", [1, 2, 3, 4, 5], index=int(cur["health"]) - 1, format_func=lambda x: SCALE_1_5[x])
            with c9:
                freetime = st.selectbox("Free Time After School", [1, 2, 3, 4, 5], index=int(cur["freetime"]) - 1, format_func=lambda x: SCALE_1_5[x])
                goout = st.selectbox("Going Out with Friends", [1, 2, 3, 4, 5], index=int(cur["goout"]) - 1, format_func=lambda x: SCALE_1_5[x])
            with c10:
                Dalc = st.selectbox("Workday Alcohol", [1, 2, 3, 4, 5], index=int(cur["Dalc"]) - 1, format_func=lambda x: SCALE_1_5[x])
                Walc = st.selectbox("Weekend Alcohol", [1, 2, 3, 4, 5], index=int(cur["Walc"]) - 1, format_func=lambda x: SCALE_1_5[x])
                romantic = st.selectbox("In Romantic Relationship", schema["categorical"]["romantic"], index=schema["categorical"]["romantic"].index(cur["romantic"]))

        submitted = st.form_submit_button("Predict Final Grade", type="primary", use_container_width=True)

    if submitted:
        student_payload = {
            "school": school,
            "sex": sex,
            "age": int(age),
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": int(Medu),
            "Fedu": int(Fedu),
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": int(traveltime),
            "studytime": int(studytime),
            "failures": int(failures),
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": int(famrel),
            "freetime": int(freetime),
            "goout": int(goout),
            "Dalc": int(Dalc),
            "Walc": int(Walc),
            "health": int(health),
            "absences": int(absences),
        }
        st.session_state["student_profile"] = student_payload

        try:
            result = predict_student_grade(
                student_data=student_payload,
                model=model,
                preprocessor=preprocessor,
                expected_features=expected_features,
                support_threshold=support_threshold,
            )

            st.markdown("---")
            st.markdown("### Prediction Output")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Grade (G3)", f"{result.predicted_grade:.2f} / 20")
            m2.metric("Percentage Equivalent", f"{(result.predicted_grade / 20.0) * 100:.1f}%")
            m3.metric("Performance Band", get_grade_band(result.predicted_grade, support_threshold))
            if st.session_state.get("actual_test_grade") is not None:
                actual_g3 = st.session_state["actual_test_grade"]
                m4.metric("Actual Test G3", f"{actual_g3:.1f} / 20", delta=f"{result.predicted_grade - actual_g3:+.2f} diff")
            else:
                m4.metric("Support Threshold", f"{support_threshold:.1f} / 20")

            if result.support_needed:
                st.markdown(f'<div class="status-warn">{result.support_message}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="status-pass">{result.support_message}</div>', unsafe_allow_html=True)

            if result.was_clipped:
                st.caption(f"Raw ANN output ({result.raw_predicted_grade:.2f}) was clipped to the valid [0, 20] grade range.")

            dataset_mean = float(df_raw[config.TARGET_COLUMN].mean())
            fig = render_grade_gauge(result.predicted_grade, support_threshold, dataset_mean)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # Practical What-If Analysis using real model inference
            st.markdown("#### Live What-If Sensitivity (Real Model Inference)")
            scenarios = []
            for label, overrides in [
                ("Current Input", {}),
                ("Increase Study Time to >10 hrs/wk", {"studytime": 4}),
                ("Zero Absences", {"absences": 0}),
                ("High Absences (15)", {"absences": 15}),
                ("If Past Failures = 0", {"failures": 0}),
            ]:
                mod_payload = {**student_payload, **overrides}
                mod_res = predict_student_grade(mod_payload, model, preprocessor, expected_features, support_threshold)
                delta = mod_res.predicted_grade - result.predicted_grade
                scenarios.append({
                    "Scenario": label,
                    "Predicted G3": f"{mod_res.predicted_grade:.2f}",
                    "Change vs Current": f"{delta:+.2f}",
                    "Support Flag": "Support Needed" if mod_res.support_needed else "On Track",
                })
            st.dataframe(pd.DataFrame(scenarios), use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def render_batch_tab(support_threshold: float) -> None:
    st.markdown("### Batch Student Prediction (CSV Upload)")
    st.write("Upload a CSV containing student attributes (without `G1`, `G2`, `G3`) to score multiple students at once.")

    try:
        model, preprocessor, metadata = cached_load_artifacts()
        X_test_raw, _ = cached_prepared_test()
    except Exception as exc:
        st.error(f"Unable to load model artifacts: {exc}")
        return

    expected_features = metadata.get("input_feature_names", list(X_test_raw.columns))

    sample_csv = X_test_raw.head(10).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Sample Input CSV (10 Test Students)",
        data=sample_csv,
        file_name="sample_students_input.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Student CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
            missing = [c for c in expected_features if c not in df_in.columns]
            if missing:
                st.error(f"Uploaded CSV is missing required columns: {missing}")
                return

            X_ordered = df_in[expected_features].copy()
            X_trans = preprocessor.transform(X_ordered).astype(np.float32)
            raw_preds = model.predict(X_trans, verbose=0).flatten()
            clipped_preds = np.clip(raw_preds, config.GRADE_MIN, config.GRADE_MAX)

            df_out = df_in.copy()
            df_out["Predicted_G3"] = np.round(clipped_preds, 2)
            df_out["Support_Status"] = np.where(
                df_out["Predicted_G3"] < support_threshold,
                "Support Needed",
                "On Track",
            )

            flagged = int((df_out["Predicted_G3"] < support_threshold).sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Students Scored", len(df_out))
            c2.metric("Average Predicted G3", f"{df_out['Predicted_G3'].mean():.2f}")
            c3.metric("Flagged for Support", f"{flagged} ({flagged / len(df_out) * 100:.1f}%)")

            st.dataframe(df_out, use_container_width=True)
            st.download_button(
                label="Download Predictions CSV",
                data=df_out.to_csv(index=False).encode("utf-8"),
                file_name="predicted_student_grades.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as exc:
            st.error(f"Batch prediction error: {exc}")


def render_performance_tab() -> None:
    st.markdown("### Model Performance & Test Set Explorer")

    eval_path = config.EVALUATION_RESULTS_DIR / "evaluation_metrics.json"
    comp_path = config.COMPARISON_RESULTS_DIR / "model_comparison.csv"
    if not eval_path.exists() or not comp_path.exists():
        st.error("Evaluation artifacts not found. Run `python -m src.train` and `python -m src.evaluate`.")
        return

    eval_data = cached_load_json(str(eval_path))
    comp_df = cached_load_csv(str(comp_path))
    metrics = eval_data["test_metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test MAE", f"{metrics['mae']:.4f}")
    c2.metric("Test RMSE", f"{metrics['rmse']:.4f}")
    c3.metric("Test MSE", f"{metrics['mse']:.4f}")
    c4.metric("Untouched Test Samples", str(eval_data["test_samples"]))

    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Interactive Test Set Explorer
    st.markdown("#### Interactive Test Set Explorer")
    try:
        model, preprocessor, _ = cached_load_artifacts()
        X_test_raw, y_test = cached_prepared_test()
        X_trans = preprocessor.transform(X_test_raw).astype(np.float32)
        y_pred = np.clip(model.predict(X_trans, verbose=0).flatten(), 0.0, 20.0)

        sample_idx = st.slider("Inspect Test Student Index", 0, len(X_test_raw) - 1, 1)
        row = X_test_raw.iloc[sample_idx]
        e1, e2, e3 = st.columns(3)
        e1.metric("Actual G3", f"{y_test[sample_idx]:.1f} / 20")
        e2.metric("Predicted G3", f"{y_pred[sample_idx]:.2f} / 20")
        e3.metric("Absolute Error", f"{abs(y_test[sample_idx] - y_pred[sample_idx]):.2f}")
        st.dataframe(pd.DataFrame([row]), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.warning(f"Test explorer unavailable: {exc}")

    col_a, col_b = st.columns(2)
    avp = config.EVALUATION_RESULTS_DIR / "actual_vs_predicted.png"
    loss_img = config.TRAINING_HISTORY_DIR / "training_vs_validation_loss.png"
    if avp.exists():
        col_a.image(str(avp), caption="Actual vs. Predicted Grades (Test Set)", use_container_width=True)
    if loss_img.exists():
        col_b.image(str(loss_img), caption="Training vs. Validation Loss", use_container_width=True)


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Student Academic Performance Calculator</div>
            <div class="hero-sub">Practical ANN Grade Prediction & Early Academic Support System</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Configuration")
    support_threshold = st.sidebar.slider(
        "Support Threshold (G3 < X)",
        min_value=5.0,
        max_value=15.0,
        value=float(config.SUPPORT_THRESHOLD),
        step=0.5,
        help="Predicted grades below this value trigger an academic support flag.",
    )
    if config.METADATA_PATH.exists():
        meta = cached_load_json(str(config.METADATA_PATH))
        st.sidebar.success(f"Active Model: {meta['selected_model_name']}")
        st.sidebar.caption(
            f"Inputs: {len(meta['input_feature_names'])} features | "
            f"Best Val MSE: {meta['best_validation_loss']:.4f}"
        )

    tab1, tab2, tab3 = st.tabs([
        "Single Student Predictor",
        "Batch CSV Prediction",
        "Model Performance & Test Explorer",
    ])

    with tab1:
        render_predictor_tab(support_threshold)
    with tab2:
        render_batch_tab(support_threshold)
    with tab3:
        render_performance_tab()


if __name__ == "__main__":
    main()
