from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras


st.set_page_config(
    page_title="Airline Satisfaction",
    page_icon="✈️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    app_dir = Path(__file__).resolve().parent
    model = keras.models.load_model(app_dir / "ann.keras")
    scaler, columns, medians = joblib.load(app_dir / "prep.joblib")
    return model, scaler, columns, medians


model, scaler, columns, medians = load_artifacts()

st.markdown(
    """
    <style>
    :root {
        --ink: #142a43;
        --muted: #64748b;
        --teal: #0e7490;
        --line: #e2e8f0;
    }
    [data-testid="stAppViewContainer"] { background: #f5f8fc; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1160px; padding: 1.5rem 1rem 4rem; }
    [data-testid="stForm"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 1.6rem 1.8rem;
        box-shadow: 0 12px 35px rgba(20, 42, 67, 0.06);
    }
    [data-testid="stForm"] h2, [data-testid="stForm"] h3 { color: var(--ink); }
    [data-testid="stForm"] [data-testid="stWidgetLabel"] p {
        color: #334155;
        font-weight: 550;
    }
    [data-testid="stFormSubmitButton"] button {
        min-height: 3rem;
        border-radius: 11px;
        font-weight: 700;
        background: #0e7490;
        border: 1px solid #0e7490;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: #155e75;
        border-color: #155e75;
    }
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.35rem 0 1.1rem;
        margin-bottom: 1.35rem;
        border-bottom: 1px solid #e2e8f0;
        color: #334155;
    }
    .brand { color: var(--ink); font-size: 1.05rem; font-weight: 800; }
    .brand-mark { color: var(--teal); margin-right: 0.45rem; }
    .topbar-note { color: var(--muted); font-size: 0.88rem; }
    .hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        padding: 2.5rem 2.8rem;
        margin-bottom: 1.2rem;
        border-radius: 24px;
        color: #fff;
        background: linear-gradient(115deg, #102d4b 0%, #124b68 60%, #0e7490 100%);
        box-shadow: 0 18px 40px rgba(16, 45, 75, 0.18);
    }
    .hero::after {
        content: "";
        position: absolute;
        width: 290px;
        height: 290px;
        right: 9%;
        top: -190px;
        border: 1px solid rgba(255,255,255,0.16);
        border-radius: 50%;
        box-shadow: 0 0 0 35px rgba(255,255,255,0.035),
                    0 0 0 70px rgba(255,255,255,0.025);
        pointer-events: none;
    }
    .hero-copy { position: relative; z-index: 1; max-width: 680px; }
    .hero-kicker {
        color: #a9e3ed;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }
    .hero h1 {
        color: #fff;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.1;
        letter-spacing: -0.04em;
        margin: 0 0 0.8rem;
    }
    .hero p { color: #d7e8f2; font-size: 1rem; line-height: 1.65; margin: 0; }
    .hero-badge {
        position: relative;
        z-index: 1;
        min-width: 155px;
        padding: 1rem 1.2rem;
        border: 1px solid rgba(255,255,255,0.22);
        border-radius: 16px;
        background: rgba(255,255,255,0.1);
        backdrop-filter: blur(8px);
    }
    .hero-badge span {
        display: block;
        color: #b7d8e4;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .hero-badge strong { display: block; color: #fff; font-size: 1.1rem; margin-top: 0.35rem; }
    .feature-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.7rem;
        margin: 0 0 1.7rem;
    }
    .feature-chip {
        padding: 0.55rem 0.85rem;
        border: 1px solid #e2e8f0;
        border-radius: 999px;
        background: #fff;
        color: #475569;
        font-size: 0.85rem;
    }
    .feature-chip strong { color: var(--ink); }
    .section-kicker {
        color: var(--teal);
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 0.3rem 0 0.4rem;
    }
    .result-card {
        padding: 1.35rem 1.5rem;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: #fff;
        box-shadow: 0 12px 35px rgba(20, 42, 67, 0.06);
    }
    .result-label { color: var(--muted); font-size: 0.85rem; font-weight: 650; }
    .result-value {
        color: var(--ink);
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        line-height: 1.2;
        margin: 0.25rem 0;
    }
    .result-footnote { color: var(--muted); font-size: 0.83rem; }
    @media (max-width: 700px) {
        .hero { align-items: flex-start; flex-direction: column; padding: 1.7rem; }
        .hero-badge { min-width: 0; }
        [data-testid="stForm"] { padding: 1.2rem; }
        .topbar-note { display: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topbar">
        <div class="brand"><span class="brand-mark">✈</span>Airline Insights</div>
        <div class="topbar-note">Passenger experience analytics</div>
    </div>
    <section class="hero">
        <div class="hero-copy">
            <div class="hero-kicker">Experience analytics · Prediction studio</div>
            <h1>Every journey tells a story.</h1>
            <p>Explore how a passenger’s trip and onboard experience shape their
            satisfaction. Enter a few details to get an instant estimate.</p>
        </div>
        <div class="hero-badge">
            <span>Powered by</span>
            <strong>Neural network</strong>
        </div>
    </section>
    <div class="feature-strip">
        <div class="feature-chip"><strong>14</strong> service touchpoints</div>
        <div class="feature-chip"><strong>0–5</strong> rating scale</div>
        <div class="feature-chip"><strong>Instant</strong> prediction</div>
    </div>
    """,
    unsafe_allow_html=True,
)

ratings = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

with st.form("passenger_details"):
    st.markdown('<div class="section-kicker">01 · Travel profile</div>', unsafe_allow_html=True)
    st.subheader("Passenger and trip")
    st.caption("Start with the passenger profile and basic flight information.")
    passenger_col, trip_col = st.columns(2)

    with passenger_col:
        gender = st.selectbox("Gender", ["Female", "Male"])
        customer_type = st.selectbox("Customer type", ["Disloyal", "Loyal"], index=1)
        age = st.slider("Age", min_value=7, max_value=85, value=40)
        travel_type = st.selectbox("Travel type", ["Personal", "Business"], index=1)

    with trip_col:
        travel_class = st.selectbox("Class", ["Eco", "Eco Plus", "Business"], index=1)
        flight_distance = st.number_input(
            "Flight distance (miles)", min_value=30, max_value=5000, value=840
        )
        departure_delay = st.number_input(
            "Departure delay (minutes)", min_value=0, max_value=1600, value=0
        )
        arrival_delay = st.number_input(
            "Arrival delay (minutes)", min_value=0, max_value=1600, value=0
        )

    st.markdown('<div class="section-kicker">02 · Onboard experience</div>', unsafe_allow_html=True)
    st.subheader("Service ratings")
    st.caption("Rate each service from 0 (low) to 5 (high).")
    rating_cols = st.columns(2)
    feature_values = {
        "Gender": {"Female": 0, "Male": 1}[gender],
        "Customer Type": {"Disloyal": 0, "Loyal": 1}[customer_type],
        "Age": age,
        "Type of Travel": {"Personal": 0, "Business": 1}[travel_type],
        "Class": {"Eco": 0, "Eco Plus": 1, "Business": 2}[travel_class],
        "Flight Distance": flight_distance,
        "Departure Delay in Minutes": departure_delay,
        "Arrival Delay in Minutes": arrival_delay,
    }

    for index, name in enumerate(ratings):
        feature_values[name] = rating_cols[index % 2].slider(
            name, min_value=0, max_value=5, value=3
        )

    submitted = st.form_submit_button(
        "Estimate satisfaction", type="primary", use_container_width=True
    )

if submitted:
    feature_values["total_delay"] = departure_delay + arrival_delay
    feature_values["avg_rating"] = sum(feature_values[name] for name in ratings) / len(ratings)

    model_input = pd.DataFrame([feature_values]).reindex(columns=columns)
    model_input = model_input.fillna(medians)
    scaled_input = scaler.transform(model_input)
    probability = float(model.predict(scaled_input, verbose=0).reshape(-1)[0])

    st.markdown('<div class="section-kicker">03 · Your estimate</div>', unsafe_allow_html=True)
    st.subheader("Prediction")
    result_col, detail_col = st.columns([1, 1.5], vertical_alignment="center")
    with result_col:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated satisfaction likelihood</div>
                <div class="result-value">{probability:.1%}</div>
                <div class="result-footnote">Based on the trip profile and service ratings</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with detail_col:
        if probability >= 0.5:
            st.success("The model predicts **satisfied**.")
        else:
            st.info("The model predicts **neutral or dissatisfied**.")
        st.caption("Likelihood scale")
        st.progress(probability)
