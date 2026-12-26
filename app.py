import pandas as pd
import streamlit as st
import config
from src.data_loader import load_data
from src.predict import load_artifacts, predict
from src.utils import load_json

st.set_page_config(page_title="Student Academic Performance Calculator", layout="wide")
artifacts = st.cache_resource(load_artifacts)

st.title("Student Academic Performance Calculator")
st.caption("ANN-based student performance prediction and early academic support")
page = st.sidebar.radio("Section", ["Overview", "Dataset", "Architecture",
                                    "Prediction", "Performance", "Limitations"])
try:
    model, prep, meta = artifacts()
    df = load_data()
except Exception as e:
    st.error(f"Could not load the project files: {e}")
    st.stop()

R = config.RESULTS
if page == "Overview":
    st.subheader("Problem")
    st.write("A university wants to identify students who may need academic support early.")
    st.subheader("Objective")
    st.write("Predict the final grade G3 (0-20) from demographic, social, study and attendance data.")
    st.subheader("How it works")
    st.write("Inputs are scaled and one-hot encoded, passed through two ReLU layers, "
             "and a linear neuron outputs the grade.")
    st.write("Built with TensorFlow/Keras, scikit-learn, pandas and Streamlit.")
elif page == "Dataset":
    st.markdown("Source: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)")
    a, b, c = st.columns(3)
    a.metric("Records", len(df)); b.metric("Input features", len(meta["features"])); c.metric("Target", "G3")
    st.dataframe(pd.DataFrame(config.FEATURES.items(), columns=["Feature", "Meaning"]))
    st.dataframe(df.head(10))
    st.bar_chart(df["G3"].value_counts().sort_index())
elif page == "Architecture":
    st.code(f"Input ({meta['input_dim']}) -> {meta['architecture']} (linear output)")
    st.write(f"Hidden activation: ReLU. Optimizer: Adam ({meta['learning_rate']}). Loss: MSE. "
             f"Batch size: {meta['batch_size']}. Selected model: {meta['selected']}, "
             f"dropout {meta['dropout']}. The improved model used dropout {config.DROPOUT} "
             f"and early stopping (patience {config.PATIENCE}).")
elif page == "Prediction":
    with st.form("student"):
        cols, values = st.columns(3), {}
        for i, (name, s) in enumerate(meta["features"].items()):
            box, label = cols[i % 3], config.FEATURES[name]
            if "options" in s:
                values[name] = box.selectbox(label, s["options"], index=s["options"].index(s["default"]))
            else:
                values[name] = box.number_input(label, s["min"], s["max"], s["default"], step=1)
        sent = st.form_submit_button("Predict grade")
    if sent:
        try:
            grade, flag = predict(values, model, prep, meta)
            st.metric("Predicted final grade (G3)", f"{grade:.2f} / 20")
            if flag:
                st.warning("Potential academic support needed.")
            else:
                st.success("No immediate support flag based on this threshold.")
            st.caption(f"An estimate only. Flag rule: below {config.SUPPORT_THRESHOLD}; "
                       "a demonstration rule, not an institutional policy.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
elif page == "Performance":
    try:
        m = load_json(R / "evaluation" / "metrics.json")
        for col, k in zip(st.columns(3), ["MAE", "MSE", "RMSE"]):
            col.metric(f"Test {k}", f"{m[k]:.3f}")
        st.write(f"Predicting the training mean gives RMSE {m['mean_baseline']['RMSE']:.3f}.")
        st.dataframe(pd.read_csv(R / "model_comparison" / "comparison.csv"))
        for p in ["training_history/loss", "training_history/mae", "evaluation/actual_vs_predicted",
                  "evaluation/residuals", "model_comparison/comparison"]:
            st.image(str(R / f"{p}.png"))
    except Exception as e:
        st.error(f"Results unavailable: {e}")
else:
    st.markdown("""
- Small dataset from two Portuguese schools; it may not apply to other universities.
- Sex, address and family background can carry bias.
- Some fields are self-reported, and absences build up during the year, which limits how early the model can be used.
- A prediction is uncertain and is not the student's actual performance.
- Never use this app as the sole basis for decisions about a student.
""")
