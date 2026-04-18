import pandas as pd
import numpy as np
import joblib

def predict_default(input_dict):
    model = joblib.load('models/best_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_columns = joblib.load('models/feature_columns.pkl')
    threshold = joblib.load('models/best_threshold.pkl')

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

    # Align columns
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    # Scale and predict
    df_scaled = scaler.transform(df.to_numpy())
    prob = model.predict_proba(df_scaled)[:, 1][0]
    prediction = "High Risk — Likely to Default" if prob >= threshold else "Low Risk — Unlikely to Default"

    # Risk score 0-100
    risk_score = round(prob * 100, 1)

    print(f"Default Probability : {prob:.2%}")
    print(f"Risk Score          : {risk_score}/100")
    print(f"Prediction          : {prediction}")
    return prob, risk_score, prediction

if __name__ == "__main__":
    # High risk customer — delayed payments, low limit
    sample = {
        'LIMIT_BAL': 20000, 'SEX': 2, 'EDUCATION': 2, 'MARRIAGE': 1, 'AGE': 35,
        'PAY_0': 2, 'PAY_2': 2, 'PAY_3': 1, 'PAY_4': 1, 'PAY_5': 0, 'PAY_6': 0,
        'BILL_AMT1': 18000, 'BILL_AMT2': 17000, 'BILL_AMT3': 16000,
        'BILL_AMT4': 15000, 'BILL_AMT5': 14000, 'BILL_AMT6': 13000,
        'PAY_AMT1': 500, 'PAY_AMT2': 500, 'PAY_AMT3': 500,
        'PAY_AMT4': 500, 'PAY_AMT5': 500, 'PAY_AMT6': 500
    }
    predict_default(sample)