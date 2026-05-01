import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import load_and_clean, engineer_features

# ── Page config ──
st.set_page_config(
    page_title="Credit Risk Scorer",
    page_icon="💳",
    layout="wide"
)

# ── Load artifacts ──
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/best_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_columns = joblib.load('models/feature_columns.pkl')
    threshold = joblib.load('models/best_threshold.pkl')
    return model, scaler, feature_columns, threshold

model, scaler, feature_columns, threshold = load_artifacts()

# ── Header ──
st.title("💳 Credit Risk Scorer")
st.markdown("*Predict the probability of credit card default using ML*")
st.divider()

# ── Sidebar inputs ──
st.sidebar.header("Applicant Profile")

limit_bal = st.sidebar.slider("Credit Limit (NT$)", 10000, 800000, 50000, step=10000)
sex = st.sidebar.selectbox("Gender", ["Male", "Female"])
education = st.sidebar.selectbox("Education", [
    "Graduate School", "University", "High School", "Others"
])
marriage = st.sidebar.selectbox("Marital Status", ["Married", "Single", "Others"])
age = st.sidebar.slider("Age", 21, 79, 35)

st.sidebar.subheader("Payment History (last 6 months)")
pay_0 = st.sidebar.selectbox("Most Recent Payment Status", [
    "Paid on time (-1)", "Minimum paid (0)",
    "1 month delay (1)", "2 months delay (2)",
    "3 months delay (3)", "4+ months delay (4)"
])
pay_2 = st.sidebar.selectbox("2 Months Ago", [
    "Paid on time (-1)", "Minimum paid (0)",
    "1 month delay (1)", "2 months delay (2)", "3+ months delay (3)"
])
pay_3 = st.sidebar.selectbox("3 Months Ago", [
    "Paid on time (-1)", "Minimum paid (0)",
    "1 month delay (1)", "2 months delay (2)", "3+ months delay (3)"
])

st.sidebar.subheader("Financial Details")
bill_amt1 = st.sidebar.slider("Latest Bill Amount (NT$)", 0, 500000, 50000, step=1000)
pay_amt1 = st.sidebar.slider("Latest Payment Amount (NT$)", 0, 500000, 5000, step=1000)
monthly_avg_bill = st.sidebar.slider("Avg Monthly Bill (NT$)", 0, 300000, 40000, step=1000)
monthly_avg_pay = st.sidebar.slider("Avg Monthly Payment (NT$)", 0, 300000, 3000, step=1000)

predict_btn = st.sidebar.button("🔮 Calculate Risk Score", use_container_width=True)

# ── Encode inputs ──
pay_map = {
    "Paid on time (-1)": -1, "Minimum paid (0)": 0,
    "1 month delay (1)": 1, "2 months delay (2)": 2,
    "3 months delay (3)": 3, "3+ months delay (3)": 3,
    "4+ months delay (4)": 4
}
edu_map = {"Graduate School": 1, "University": 2, "High School": 3, "Others": 4}
sex_map = {"Male": 1, "Female": 2}
mar_map = {"Married": 1, "Single": 2, "Others": 3}

def build_input():
    p0 = pay_map[pay_0]
    p2 = pay_map[pay_2]
    p3 = pay_map[pay_3]
    return {
        'LIMIT_BAL': limit_bal,
        'SEX': sex_map[sex],
        'EDUCATION': edu_map[education],
        'MARRIAGE': mar_map[marriage],
        'AGE': age,
        'PAY_0': p0, 'PAY_2': p2, 'PAY_3': p3,
        'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0,
        'BILL_AMT1': bill_amt1,
        'BILL_AMT2': monthly_avg_bill, 'BILL_AMT3': monthly_avg_bill,
        'BILL_AMT4': monthly_avg_bill, 'BILL_AMT5': monthly_avg_bill,
        'BILL_AMT6': monthly_avg_bill,
        'PAY_AMT1': pay_amt1,
        'PAY_AMT2': monthly_avg_pay, 'PAY_AMT3': monthly_avg_pay,
        'PAY_AMT4': monthly_avg_pay, 'PAY_AMT5': monthly_avg_pay,
        'PAY_AMT6': monthly_avg_pay
    }

def predict(input_dict):
    df = pd.DataFrame([input_dict])

    # Engineer features
    pay_cols = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
    df['avg_pay_delay'] = df[pay_cols].mean(axis=1)
    bill_cols = ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6']
    df['avg_bill_amt'] = df[bill_cols].mean(axis=1)
    pay_amt_cols = ['PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']
    df['avg_pay_amt'] = df[pay_amt_cols].mean(axis=1)
    df['pay_to_bill_ratio'] = df['avg_pay_amt'] / (df['avg_bill_amt'] + 1)
    df['credit_utilisation'] = df['BILL_AMT1'] / (df['LIMIT_BAL'] + 1)
    df.fillna(0, inplace=True)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    scaled = scaler.transform(df.to_numpy())
    prob = model.predict_proba(scaled)[:, 1][0]
    return prob, scaled, df

# ── Gauge chart ──
def draw_gauge(score):
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={'projection': 'polar'})
    ax.set_theta_offset(np.pi)
    ax.set_theta_direction(-1)
    ax.set_thetamin(0)
    ax.set_thetamax(180)

    # Background arc
    theta = np.linspace(0, np.pi, 100)
    ax.plot(theta, [1]*100, color='lightgrey', linewidth=20, solid_capstyle='round')

    # Color zones
    ax.plot(np.linspace(0, np.pi*0.33, 33), [1]*33,
            color='#2ecc71', linewidth=20, solid_capstyle='round')
    ax.plot(np.linspace(np.pi*0.33, np.pi*0.66, 33), [1]*33,
            color='#f39c12', linewidth=20, solid_capstyle='round')
    ax.plot(np.linspace(np.pi*0.66, np.pi, 33), [1]*33,
            color='#e74c3c', linewidth=20, solid_capstyle='round')

    # Needle
    needle_angle = np.pi * (score / 100)
    ax.annotate("", xy=(needle_angle, 0.75), xytext=(needle_angle, 0),
                arrowprops=dict(arrowstyle='->', color='black', lw=2.5))

    ax.set_ylim(0, 1.2)
    ax.axis('off')
    ax.text(np.pi/2, -0.3, f"{score}/100", ha='center', va='center',
            fontsize=22, fontweight='bold', transform=ax.transData)
    plt.tight_layout()
    return fig

# ── Main ──
if predict_btn:
    input_dict = build_input()
    prob, scaled, df_aligned = predict(input_dict)
    risk_score = round(prob * 100, 1)

    if risk_score < 30:
        risk = "🟢 Low Risk — Approve"
        tier = "APPROVE"
    elif risk_score < 60:
        risk = "🟡 Medium Risk — Review"
        tier = "REVIEW"
    else:
        risk = "🔴 High Risk — Decline"
        tier = "DECLINE"

    # ── Metrics row ──
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Default Probability", f"{prob:.1%}")
    with col2:
        st.metric("Risk Score", f"{risk_score}/100")
    with col3:
        st.metric("Decision", tier)

    st.divider()

    # ── Gauge ──
    col_g, col_info = st.columns([1, 1])
    with col_g:
        st.subheader("Risk Score Gauge")
        fig = draw_gauge(risk_score)
        st.pyplot(fig)

    with col_info:
        st.subheader("Risk Assessment")
        st.markdown(f"### {risk}")
        st.markdown(f"""
        **Default Probability:** {prob:.1%}

        **Decision Threshold:** {threshold:.2f}

        **Credit Utilisation:** {(input_dict['BILL_AMT1'] / (input_dict['LIMIT_BAL'] + 1)):.1%}

        **Avg Payment Delay:** {np.mean([pay_map[pay_0], pay_map[pay_2], pay_map[pay_3]]):.1f} months
        """)

    st.divider()

    # ── SHAP ──
    st.subheader("🔍 Key Risk Drivers")
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(scaled)
        shap_df = pd.DataFrame({
            'Feature': feature_columns,
            'SHAP Value': shap_values[0]
        }).sort_values('SHAP Value', key=abs, ascending=False).head(10)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in shap_df['SHAP Value']]
        ax2.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
        ax2.axvline(0, color='black', linewidth=0.8)
        ax2.set_xlabel("SHAP Value")
        ax2.set_title("Top 10 Risk Drivers for This Applicant")
        ax2.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig2)
        st.caption("🔴 Red = increases default risk | 🟢 Green = decreases default risk")
    except Exception as e:
        st.warning(f"SHAP unavailable: {e}")

else:
    st.info("👈 Configure the applicant profile in the sidebar and click **Calculate Risk Score**")
    st.subheader("About this App")
    st.markdown("""
    This app uses a **Gradient Boosting model** trained on the UCI Credit Card Default dataset.

    **Model Performance:**
    - AUC-ROC: 0.77
    - Dataset: 30,000 Taiwan credit card holders
    - Imbalance handling: SMOTETomek

    **Top Default Drivers identified by SHAP:**
    1. PAY_0 — Most recent payment status
    2. avg_pay_delay — Average payment delay
    3. LIMIT_BAL — Credit limit
    4. avg_pay_amt — Average payment amount
    5. credit_utilisation — Bill to limit ratio
    """)