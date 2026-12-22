import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go

# ================= CONFIGURATION =================

st.set_page_config(
    page_title="MotionSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

configs = list((ROOT / "artifacts").rglob("frontend_config.json"))

if not configs:
    st.error("Artifacts not found. Please extract the Colab ZIP.")
    st.stop()

ARTIFACTS = configs[0].parent
RESULTS = ARTIFACTS / "results"
SAMPLES = ARTIFACTS / "samples"

with open(ARTIFACTS / "frontend_config.json") as f:
    config = json.load(f)

with open(ARTIFACTS / "labels.json") as f:
    labels = json.load(f)

with open(RESULTS / "metrics.json") as f:
    metrics = json.load(f)

SENSOR_COLUMNS = config.get(
    "sensor_columns",
    ["Acc_X", "Acc_Y", "Acc_Z",
     "Gyro_X", "Gyro_Y", "Gyro_Z"]
)

WINDOW_SIZE = config.get("window_size", 128)
THRESHOLD = config.get("confidence_threshold", 0.70)

CLASS_NAMES = [
    labels[str(i)] for i in range(len(labels))
]

# ================= STYLING =================

st.markdown("""

<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F1F5F9;
    color: #334155;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

h1, h2, h3, h4 {
    color: #173B65 !important;
    font-weight: 700 !important;
    letter-spacing: -0.5px;
}

[data-testid="stSidebar"] h1 {
    font-size: 26px;
    font-weight: 800;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #F8FAFC;
    padding: 12px;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #EFF6FF;
    border-color: #93C5FD;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(15,23,42,0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 500;
}

[data-testid="stMetricValue"] {
    color: #173B65;
    font-weight: 700;
    font-size: 30px;
}

.hero {
    background: linear-gradient(120deg, #173B65, #2563EB);
    padding: 38px;
    border-radius: 18px;
    margin-bottom: 28px;
    box-shadow: 0 8px 24px rgba(23,59,101,0.15);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 38px;
    margin: 0;
    font-weight: 800;
}

.hero p {
    color: #DBEAFE !important;
    font-size: 15px;
    margin-top: 10px;
}

.stButton > button {
    background: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    padding: 12px 24px;
    font-weight: 600;
    width: 100%;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #1D4ED8;
    color: #FFFFFF;
    box-shadow: 0 4px 12px rgba(37,99,235,0.2);
}

[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #F8FAFC;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: #FFFFFF;
    padding: 8px;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    padding: 12px 20px;
    font-weight: 600;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #E2E8F0;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

</style>

""", unsafe_allow_html=True)

# ================= MODEL LOADING =================

@st.cache_resource
def load_resources():

    models = {
        "LSTM": tf.keras.models.load_model(
            ARTIFACTS / "models" / "lstm_model.keras",
            compile=False
        ),
        "BiLSTM": tf.keras.models.load_model(
            ARTIFACTS / "models" / "bilstm_model.keras",
            compile=False
        )
    }

    scaler = joblib.load(ARTIFACTS / "scaler.pkl")

    return models, scaler


try:
    models, scaler = load_resources()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ================= HELPER FUNCTIONS =================

def percentage(value):
    value = float(value)
    return value * 100 if value <= 1 else value


def prepare_input(df):

    missing = [
        c for c in SENSOR_COLUMNS if c not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing sensor columns: {missing}")

    data = df[SENSOR_COLUMNS].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float32)

    if len(data) == 0:
        raise ValueError("CSV is empty.")

    if not np.isfinite(data).all():
        raise ValueError("CSV contains invalid or missing values.")

    if len(data) < WINDOW_SIZE:

        padding = WINDOW_SIZE - len(data)

        data = np.pad(
            data,
            ((padding // 2, padding - padding // 2), (0, 0)),
            mode="edge"
        )

    elif len(data) > WINDOW_SIZE:

        data = data[:WINDOW_SIZE]

    scaled = scaler.transform(data)

    return scaled.reshape(
        1, WINDOW_SIZE, len(SENSOR_COLUMNS)
    )


def predict(model_name, data):

    start = time.perf_counter()

    probabilities = models[model_name].predict(
        data, verbose=0
    )[0]

    elapsed = (time.perf_counter() - start) * 1000

    index = int(np.argmax(probabilities))

    confidence = float(probabilities[index])

    return {
        "activity": CLASS_NAMES[index],
        "confidence": confidence,
        "probabilities": probabilities,
        "time": elapsed,
        "status": (
            "Confident"
            if confidence >= THRESHOLD
            else "Uncertain"
        )
    }


def show_image(filename):

    path = RESULTS / filename

    if path.exists():
        st.image(str(path), use_container_width=True)


def sensor_chart(df, columns, title):

    fig = go.Figure()

    seconds = np.arange(len(df)) / config.get(
        "sampling_rate", 50
    )

    for column in columns:

        if column in df.columns:

            fig.add_trace(go.Scatter(
                x=seconds,
                y=df[column],
                mode="lines",
                name=column
            ))

    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis_title="Time (seconds)",
        yaxis_title="Sensor value",
        height=350
    )

    st.plotly_chart(fig, use_container_width=True)


def probability_chart(result, name):

    df = pd.DataFrame({
        "Activity": CLASS_NAMES,
        "Probability": result["probabilities"] * 100
    }).sort_values("Probability")

    fig = px.bar(
        df,
        x="Probability",
        y="Activity",
        orientation="h",
        title=f"{name} Prediction Probabilities",
        color="Probability",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=430,
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)


def select_data(key):

    source = st.radio(
        "Select input source",
        ["Built-in sample", "Upload CSV"],
        horizontal=True,
        key=f"{key}_source"
    )

    if source == "Built-in sample":

        files = sorted(SAMPLES.glob("*.csv"))

        if not files:
            st.warning("No sample files found.")
            return None

        selected = st.selectbox(
            "Select activity sample",
            files,
            format_func=lambda x: x.stem.replace("_", " ").title(),
            key=f"{key}_sample"
        )

        return pd.read_csv(selected)

    uploaded = st.file_uploader(
        "Upload sensor CSV",
        type=["csv"],
        key=f"{key}_upload"
    )

    if uploaded is not None:
        return pd.read_csv(uploaded)

    return None


# ================= SIDEBAR =================

with st.sidebar:

    st.title("MotionSense AI")

    st.caption("Human Activity Intelligence Platform")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Activity Recognition",
            "Sensor Analytics",
            "Model Evaluation",
            "Confidence Monitoring"
        ]
    )

    st.divider()

    st.success("All models operational")

    st.caption("Architecture: LSTM + BiLSTM")
    st.caption(f"Window size: {WINDOW_SIZE}")
    st.caption(f"Activity classes: {len(CLASS_NAMES)}")
    st.caption("Dataset: UCI HAPT")


# ================= DASHBOARD =================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>MotionSense AI</h1>
        <p>Human Activity and Postural Transition Recognition</p>
        <p>Deep Learning • Sensor Analytics • Confidence Monitoring</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Activity Classes", len(CLASS_NAMES))
    c2.metric("Participants", config.get("participants", 30))
    c3.metric("Sensor Features", len(SENSOR_COLUMNS))
    c4.metric("Sampling Rate", "50 Hz")

    st.subheader("Model Performance")

    c1, c2 = st.columns(2)

    for column, name in zip([c1, c2], ["LSTM", "BiLSTM"]):

        with column:

            st.markdown(f"### {name}")

            st.metric(
                "Test Accuracy",
                f"{percentage(metrics[name]['accuracy']):.2f}%"
            )

            st.metric(
                "F1 Score",
                f"{percentage(metrics[name]['f1_score']):.2f}%"
            )

    st.divider()

    st.subheader("Dataset Distribution")

    a, b, c = st.columns(3)

    a.metric(
        "Training Windows",
        config.get("training_samples", "N/A")
    )

    b.metric(
        "Validation Windows",
        config.get("validation_samples", "N/A")
    )

    c.metric(
        "Testing Windows",
        config.get("testing_samples", "N/A")
    )

    st.subheader("Supported Activity Classes")

    st.dataframe(
        pd.DataFrame({
            "Class": range(1, len(CLASS_NAMES) + 1),
            "Activity": CLASS_NAMES
        }),
        hide_index=True,
        use_container_width=True
    )

    show_image("performance_comparison.png")


# ================= ACTIVITY DETECTION =================

elif page == "Activity Recognition":

    st.title("Human Activity Recognition")

    st.caption("Predict human activity using both trained models.")

    df = select_data("detection")

    if df is not None:

        st.subheader("Input Signal Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.caption(
            f"Prediction uses {WINDOW_SIZE} readings. "
            "Long inputs use the first window; short inputs are edge-padded."
        )

        if st.button("Analyze Sensor Data"):

            try:

                data = prepare_input(df)

                results = {
                    name: predict(name, data)
                    for name in models
                }

                st.session_state["predictions"] = results

                st.subheader("Activity Recognition Results")

                columns = st.columns(2)

                for column, (name, result) in zip(
                    columns, results.items()
                ):

                    with column:

                        st.markdown(f"### {name}")

                        st.metric(
                            "Predicted Activity",
                            result["activity"]
                        )

                        st.metric(
                            "Confidence",
                            f"{result['confidence']:.2%}"
                        )

                        st.progress(result["confidence"])

                        st.caption(
                            f"Inference: {result['time']:.2f} ms"
                        )

                        if result["status"] == "Confident":
                            st.success("Confident prediction")
                        else:
                            st.warning("Uncertain prediction")

                        probability_chart(result, name)

                lstm = results["LSTM"]
                bilstm = results["BiLSTM"]

                st.subheader("Prediction Reliability Assessment")

                if lstm["activity"] != bilstm["activity"]:

                    st.warning(
                        "Model disagreement detected. "
                        "Manual verification is recommended."
                    )

                elif min(
                    lstm["confidence"],
                    bilstm["confidence"]
                ) < THRESHOLD:

                    st.warning(
                        "Models agree, but at least one model "
                        "has low confidence."
                    )

                else:

                    st.success(
                        f"Consensus activity: "
                        f"{lstm['activity']}"
                    )

            except Exception as e:
                st.error(str(e))

        st.divider()

        sensor_chart(
            df, SENSOR_COLUMNS[:3], "Accelerometer Signals"
        )

        sensor_chart(
            df, SENSOR_COLUMNS[3:], "Gyroscope Signals"
        )


# ================= SENSOR ANALYSIS =================

elif page == "Sensor Analytics":

    st.title("Sensor Signal Analysis")

    df = select_data("sensor")

    if df is not None:

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Readings", len(df))
        c2.metric("Features", len(SENSOR_COLUMNS))

        c3.metric(
            "Duration",
            f"{len(df) / config.get('sampling_rate', 50):.2f} s"
        )

        sensor_chart(
            df, SENSOR_COLUMNS[:3], "Accelerometer Analysis"
        )

        sensor_chart(
            df, SENSOR_COLUMNS[3:], "Gyroscope Analysis"
        )

        st.subheader("Statistical Analysis")

        available = [
            c for c in SENSOR_COLUMNS if c in df.columns
        ]

        if available:
            st.dataframe(
                df[available].describe(),
                use_container_width=True
            )


# ================= MODEL COMPARISON =================

elif page == "Model Evaluation":

    st.title("LSTM vs BiLSTM")

    comparison = []

    for name in ["LSTM", "BiLSTM"]:

        for metric in [
            "accuracy", "precision", "recall",
            "f1_score", "roc_auc"
        ]:

            if metric in metrics[name]:

                comparison.append({
                    "Model": name,
                    "Metric": metric.replace("_", " ").title(),
                    "Score": percentage(metrics[name][metric])
                })

    comparison_df = pd.DataFrame(comparison)

    fig = px.bar(
        comparison_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2f",
        color_discrete_sequence=["#2563EB", "#0D9488"]
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        yaxis_title="Score (%)",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        comparison_df.pivot(
            index="Metric",
            columns="Model",
            values="Score"
        ).round(2),
        use_container_width=True
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Training Curves",
        "Confusion Matrices",
        "ROC Curves",
        "Class Performance"
    ])

    with tab1:

        a, b = st.columns(2)

        with a:
            show_image("LSTM_training.png")

        with b:
            show_image("BiLSTM_training.png")

        show_image("training_comparison.png")

    with tab2:

        a, b = st.columns(2)

        with a:
            show_image("LSTM_confusion_matrix.png")

        with b:
            show_image("BiLSTM_confusion_matrix.png")

    with tab3:

        a, b = st.columns(2)

        with a:
            show_image("LSTM_roc_curves.png")

        with b:
            show_image("BiLSTM_roc_curves.png")

    with tab4:

        show_image("activity_comparison.png")

        path = RESULTS / "class_comparison.csv"

        if path.exists():
            st.dataframe(
                pd.read_csv(path),
                use_container_width=True
            )


# ================= SELF-AWARENESS =================

elif page == "Confidence Monitoring":

    st.title("AI Confidence and Uncertainty Monitoring")

    st.info(
        "MotionSense AI monitors its prediction confidence "
        "and identifies situations where its output may "
        "require human verification."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Confidence Threshold", f"{THRESHOLD:.0%}")
    c2.metric("Models Monitored", 2)
    c3.metric("Monitoring", "Active")

    st.subheader("Confidence Assessment Criteria")

    st.markdown(f"""
    - **High confidence:** 90% or above.
    - **Confident:** {THRESHOLD:.0%} or above, but below 90%.
    - **Uncertain:** Below {THRESHOLD:.0%}.
    - **Model disagreement:** Human verification recommended.
    """)

    st.caption(
        "The confidence threshold is experimental. "
        "Softmax confidence is not a calibrated guarantee "
        "of prediction correctness."
    )

    if "predictions" in st.session_state:

        st.subheader("Latest Prediction Assessment")

        results = st.session_state["predictions"]

        for name, result in results.items():

            confidence = result["confidence"]

            st.markdown(f"### {name}")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence * 100,
                number={"suffix": "%"},
                title={"text": result["activity"]},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2563EB"},
                    "steps": [
                        {
                            "range": [0, THRESHOLD * 100],
                            "color": "#FECACA"
                        },
                        {
                            "range": [THRESHOLD * 100, 90],
                            "color": "#FDE68A"
                        },
                        {
                            "range": [90, 100],
                            "color": "#BBF7D0"
                        }
                    ],
                    "threshold": {
                        "line": {"color": "#173B65", "width": 4},
                        "value": THRESHOLD * 100
                    }
                }
            ))

            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                height=300
            )

            st.plotly_chart(fig, use_container_width=True)

            if confidence >= 0.90:
                st.success("High confidence prediction.")
            elif confidence >= THRESHOLD:
                st.info("Prediction meets confidence threshold.")
            else:
                st.warning(
                    "The model is uncertain about this prediction. "
                    "Human verification recommended."
                )

        if results["LSTM"]["activity"] != results["BiLSTM"]["activity"]:
            st.warning("Model disagreement detected.")

    else:

        st.info(
            "Run a prediction from Activity Recognition "
            "to view confidence monitoring."
        )

    st.subheader("Test Set Confidence Analysis")

    path = RESULTS / "confidence_analysis.json"

    if path.exists():

        with open(path) as f:
            confidence_data = json.load(f)

        confidence_df = pd.DataFrame(confidence_data)

        st.dataframe(
            confidence_df,
            use_container_width=True
        )

    st.subheader("Decision Monitoring Pipeline")

    st.code(
        "Sensor Input\n"
        "     ↓\n"
        "LSTM + BiLSTM Prediction\n"
        "     ↓\n"
        "Confidence Evaluation\n"
        "     ↓\n"
        "Model Agreement Check\n"
        "     ↓\n"
        "Confident / Uncertain Decision",
        language="text"
    )

    st.caption(
        "This is functional uncertainty monitoring, "
        "not human-like consciousness or true self-awareness."
    )

st.divider()

st.caption(
    "MotionSense AI | Deep Learning Project | "
    "Human Activity Recognition"
)