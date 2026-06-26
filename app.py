import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_FILE, META_FILE


st.set_page_config(
    page_title="Churn Intelligence Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(0, 188, 212, 0.16), transparent 32%),
            radial-gradient(circle at bottom right, rgba(255, 122, 89, 0.13), transparent 30%),
            linear-gradient(135deg, #07111F 0%, #0D1B2A 48%, #101820 100%);
        color: #EAF2F8;
    }

    header[data-testid="stHeader"] {
        background: rgba(7, 17, 31, 0.0);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1320 0%, #111827 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    [data-testid="stSidebar"] * {
        color: #EAF2F8;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-hero {
        padding: 28px 32px;
        border-radius: 26px;
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.18), rgba(249, 115, 22, 0.12));
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.28);
        margin-bottom: 28px;
    }

    .hero-label {
        display: inline-block;
        padding: 7px 13px;
        border-radius: 999px;
        background: rgba(45, 212, 191, 0.13);
        border: 1px solid rgba(45, 212, 191, 0.32);
        color: #7DD3FC;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .hero-title {
        color: #FFFFFF;
        font-size: 2.55rem;
        font-weight: 800;
        line-height: 1.12;
        margin-bottom: 10px;
    }

    .hero-desc {
        color: #B8C7D9;
        max-width: 820px;
        font-size: 1.02rem;
        line-height: 1.7;
        margin-bottom: 0;
    }

    .section-card {
        padding: 24px;
        border-radius: 24px;
        background: rgba(255, 255, 255, 0.075);
        border: 1px solid rgba(255, 255, 255, 0.11);
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
        margin-bottom: 22px;
    }

    .section-title {
        color: #FFFFFF;
        font-size: 1.28rem;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .section-subtitle {
        color: #AAB7C6;
        font-size: 0.93rem;
        margin-bottom: 18px;
    }

    .model-box {
        padding: 18px;
        border-radius: 20px;
        background: rgba(15, 23, 42, 0.86);
        border: 1px solid rgba(125, 211, 252, 0.2);
        margin-bottom: 16px;
    }

    .model-box-title {
        color: #7DD3FC;
        font-weight: 800;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 8px;
    }

    .model-box-value {
        color: #FFFFFF;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    .result-card {
        padding: 24px 28px;
        border-radius: 24px;
        margin-top: 20px;
        box-shadow: 0 20px 55px rgba(0, 0, 0, 0.28);
    }

    .result-danger {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.23), rgba(127, 29, 29, 0.34));
        border: 1px solid rgba(248, 113, 113, 0.42);
    }

    .result-safe {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.21), rgba(6, 78, 59, 0.34));
        border: 1px solid rgba(52, 211, 153, 0.42);
    }

    .result-title {
        color: #FFFFFF;
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 7px;
    }

    .result-desc {
        color: #D7E2EE;
        font-size: 0.98rem;
        margin-bottom: 0;
    }

    .warning-box {
        padding: 24px;
        border-radius: 22px;
        background: rgba(251, 191, 36, 0.14);
        border: 1px solid rgba(251, 191, 36, 0.35);
        color: #FDE68A;
        margin-top: 18px;
    }

    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 20px;
        padding: 18px 18px;
        box-shadow: 0 14px 35px rgba(0, 0, 0, 0.18);
    }

    div[data-testid="stMetric"] label {
        color: #9FB3C8 !important;
        font-weight: 700;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: 800;
    }

    .stButton > button {
        width: 100%;
        border: none;
        border-radius: 16px;
        padding: 0.78rem 1.2rem;
        background: linear-gradient(135deg, #06B6D4 0%, #F97316 100%);
        color: #FFFFFF;
        font-weight: 800;
        letter-spacing: 0.02em;
        box-shadow: 0 16px 35px rgba(6, 182, 212, 0.2);
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 20px 42px rgba(249, 115, 22, 0.23);
        color: #FFFFFF;
    }

    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] {
        border-radius: 14px !important;
    }

    label {
        color: #D5DEE9 !important;
        font-weight: 600 !important;
    }

    .stDataFrame {
        border-radius: 18px;
        overflow: hidden;
    }

    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.065);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.10);
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }
</style>
"""


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def format_feature_name(column_name):
    return column_name.replace("_", " ").title()


@st.cache_resource
def load_artifacts():
    loaded_model = joblib.load(MODEL_FILE)
    loaded_metadata = joblib.load(META_FILE)
    return loaded_model, loaded_metadata


st.markdown(
    """
    <div class="main-hero">
        <div class="hero-label">Machine Learning Deployment</div>
        <div class="hero-title">Churn Intelligence Dashboard</div>
        <p class="hero-desc">
            Dashboard prediksi churn pelanggan berbasis model machine learning terbaik.
            Masukkan karakteristik pelanggan, lalu sistem akan memberikan estimasi apakah
            pelanggan berisiko churn atau tetap aktif.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


if not MODEL_FILE.exists() or not META_FILE.exists():
    st.markdown(
        """
        <div class="warning-box">
            <b>Model belum tersedia.</b><br>
            Jalankan notebook sampai tahap deployment agar file
            <b>best_churn_model.joblib</b> dan <b>churn_model_metadata.joblib</b>
            terbentuk di folder <b>artifacts</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


model, meta = load_artifacts()

best_model_name = meta.get("best_model_name", "-")
best_scenario = meta.get("best_scenario", "-")
metric_info = meta.get("best_metrics", {})

with st.sidebar:
    st.markdown("### Model Summary")

    st.markdown(
        f"""
        <div class="model-box">
            <div class="model-box-title">Best Model</div>
            <p class="model-box-value">{best_model_name}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="model-box">
            <div class="model-box-title">Scenario</div>
            <p class="model-box-value">{best_scenario}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption("Model dimuat dari folder artifacts.")


if metric_info:
    metric_col_1, metric_col_2, metric_col_3, metric_col_4 = st.columns(4)

    metric_col_1.metric("Accuracy", f"{metric_info.get('accuracy', 0):.3f}")
    metric_col_2.metric("Precision", f"{metric_info.get('precision', 0):.3f}")
    metric_col_3.metric("Recall", f"{metric_info.get('recall', 0):.3f}")
    metric_col_4.metric("F1-score", f"{metric_info.get('f1_score', 0):.3f}")


st.markdown(
    """
    <div class="section-card">
        <div class="section-title">Form Input Pelanggan</div>
        <div class="section-subtitle">
            Isi nilai fitur pelanggan sesuai data yang ingin diprediksi.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


expected_features = meta["final_features"]
numeric_profile = meta.get("numeric_profile", {})
category_options = meta.get("category_options", {})

form_values = {}

with st.form("customer_churn_form"):
    input_columns = st.columns(3)

    for index, feature in enumerate(expected_features):
        active_column = input_columns[index % 3]
        label_name = format_feature_name(feature)

        with active_column:
            if feature in category_options:
                options = category_options[feature] or ["Unknown"]

                form_values[feature] = st.selectbox(
                    label=label_name,
                    options=options,
                    key=f"select_{feature}",
                )
            else:
                stat = numeric_profile.get(feature, {})

                default_value = float(stat.get("median", 0.0) or 0.0)
                min_value = float(stat.get("min", default_value) or 0.0)
                max_value = float(stat.get("max", default_value) or default_value)

                if min_value == max_value:
                    max_value = min_value + 1.0

                step_value = 1.0 if float(default_value).is_integer() else 0.01

                form_values[feature] = st.number_input(
                    label=label_name,
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value,
                    step=step_value,
                    key=f"number_{feature}",
                )

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Jalankan Prediksi")


if submitted:
    input_df = pd.DataFrame([form_values], columns=expected_features)

    prediction = int(model.predict(input_df)[0])

    churn_probability = None
    if hasattr(model, "predict_proba"):
        churn_probability = float(model.predict_proba(input_df)[0][1])

    if prediction == 1:
        st.markdown(
            """
            <div class="result-card result-danger">
                <div class="result-title">Pelanggan Berpotensi Churn</div>
                <p class="result-desc">
                    Model memprediksi bahwa pelanggan memiliki risiko berhenti menggunakan layanan.
                    Pelanggan seperti ini perlu diprioritaskan untuk strategi retensi.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result-card result-safe">
                <div class="result-title">Pelanggan Cenderung Tidak Churn</div>
                <p class="result-desc">
                    Model memprediksi bahwa pelanggan masih cenderung aktif dan tidak berhenti
                    menggunakan layanan.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if churn_probability is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        probability_col_1, probability_col_2 = st.columns([1, 3])
        probability_col_1.metric("Probabilitas Churn", f"{churn_probability:.2%}")

    st.markdown("### Data Input yang Diproses")
    st.dataframe(input_df, use_container_width=True)


with st.expander("Lihat Ringkasan Perbandingan Model"):
    comparison = meta.get("comparison_table")

    if comparison is not None:
        comparison_df = pd.DataFrame(comparison)
        st.dataframe(comparison_df, use_container_width=True)
    else:
        st.info("Ringkasan perbandingan model belum tersedia.")