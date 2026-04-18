import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def load_and_clean(path):
    df = pd.read_csv(path)
    
    # Rename target
    df = df.rename(columns={'default.payment.next.month': 'default'})
    
    # Drop ID column
    df.drop(columns=['ID'], inplace=True)
    
    # Remove invalid category values
    df = df[df['EDUCATION'] != 0]
    df = df[df['MARRIAGE'] != 0]
    
    return df

def engineer_features(df):
    # Average payment delay across 6 months
    pay_cols = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
    df['avg_pay_delay'] = df[pay_cols].mean(axis=1)
    
    # Average bill amount
    bill_cols = ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6']
    df['avg_bill_amt'] = df[bill_cols].mean(axis=1)
    
    # Average payment amount
    pay_amt_cols = ['PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']
    df['avg_pay_amt'] = df[pay_amt_cols].mean(axis=1)
    
    # Payment to bill ratio
    df['pay_to_bill_ratio'] = df['avg_pay_amt'] / (df['avg_bill_amt'] + 1)
    
    # Credit utilisation
    df['credit_utilisation'] = df['BILL_AMT1'] / (df['LIMIT_BAL'] + 1)
    
    # Fill any NaNs produced by division
    df.fillna(0, inplace=True)
    
    return df
    

def split_and_scale(df):
    X = df.drop(columns=['default'])
    y = df['default'].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(X.columns.tolist(), 'models/feature_columns.pkl')
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()

if __name__ == "__main__":
    df = load_and_clean('data/UCI_Credit_Card.csv')
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, features = split_and_scale(df)
    print(f"Train size: {X_train.shape}")
    print(f"Test size: {X_test.shape}")
    print(f"Features: {len(features)}")
    print("Preprocessing complete.")