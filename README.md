## 🚀 Live Demo
https://credit-risk-scoring-2u8efff6kmctzk3jxgeuys.streamlit.app/

# Credit Risk Scoring Model

Binary classification model to predict credit card default risk.

## Results
| Model | AUC-ROC | F1 (Default) |
|---|---|---|
| Gradient Boosting | 0.7691 | 0.53 |
| XGBoost | 0.7647 | 0.51 |
| Logistic Regression | 0.7098 | 0.47 |

## Key Findings
- PAY_0 (most recent payment status) is the strongest default predictor
- Engineered features avg_pay_delay and credit_utilisation ranked 2nd and 5th by SHAP
- Age 60+ has highest default rate — counter-intuitive finding from EDA
- SMOTETomek used to handle severe 78:22 class imbalance

## Project Structure
churn-prediction/
├── data/               # Raw dataset (not tracked)
├── notebooks/          # EDA notebook
├── src/
│   ├── preprocess.py   # Cleaning & feature engineering
│   ├── train.py        # Model training & evaluation
│   ├── explain.py      # SHAP explainability
│   └── predict.py      # Inference with risk score
├── models/             # Saved model files (not tracked)
└── requirements.txt

## Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/predict.py

## Tech Stack
Python · Scikit-learn · XGBoost · SHAP · SMOTETomek · Pandas · Matplotlib