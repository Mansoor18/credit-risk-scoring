import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.combine import SMOTETomek
from preprocess import load_and_clean, engineer_features, split_and_scale
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt

def apply_smotetomek(X_train, y_train):
    smt = SMOTETomek(random_state=42)
    X_res, y_res = smt.fit_resample(X_train, y_train)
    unique, counts = np.unique(y_res, return_counts=True)
    print(f"After SMOTETomek — Class distribution: {dict(zip(unique, counts))}")
    return X_res, y_res

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print(f"AUC-ROC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))
    return auc

def train_all(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1,
                                  eval_metric='logloss', random_state=42)
    }

    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        auc = evaluate_model(name, model, X_test, y_test)
        results[name] = (auc, model)

    best_name = max(results, key=lambda k: results[k][0])
    best_model = results[best_name][1]
    print(f"\n✅ Best Model: {best_name} with AUC-ROC: {results[best_name][0]:.4f}")

    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/best_model.pkl')
    print("✅ Model saved to models/best_model.pkl")

    return best_model, best_name

if __name__ == "__main__":
    df = load_and_clean('data/UCI_Credit_Card.csv')
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, features = split_and_scale(df)

    print("Applying SMOTETomek...")
    X_train_res, y_train_res = apply_smotetomek(X_train, y_train)

    print("\nTraining models...")
    best_model, best_name = train_all(X_train_res, X_test, y_train_res, y_test)

    

def tune_threshold(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)

    # Plot precision-recall tradeoff
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, precisions[:-1], label='Precision', color='steelblue')
    plt.plot(thresholds, recalls[:-1], label='Recall', color='orange')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Precision-Recall Tradeoff')
    plt.legend()
    plt.grid(True)
    plt.savefig('models/threshold_tuning.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Threshold plot saved")

    # Find best F1 threshold
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = f1_scores.argmax()
    best_threshold = thresholds[best_idx]
    
    print(f"\n✅ Optimal Threshold (best F1): {best_threshold:.2f}")
    print(f"   Precision : {precisions[best_idx]:.2f}")
    print(f"   Recall    : {recalls[best_idx]:.2f}")
    print(f"   F1 Score  : {f1_scores[best_idx]:.2f}")

    # Show results at this threshold
    y_pred_tuned = (y_prob >= best_threshold).astype(int)
    print(f"\nClassification Report at Optimal Threshold:")
    print(classification_report(y_test, y_pred_tuned, target_names=['No Default', 'Default']))
    
    # Save threshold
    joblib.dump(best_threshold, 'models/best_threshold.pkl')
    print(f"✅ Threshold saved to models/best_threshold.pkl")
    y_prob = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)

    # Plot precision-recall tradeoff
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, precisions[:-1], label='Precision', color='steelblue')
    plt.plot(thresholds, recalls[:-1], label='Recall', color='orange')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Precision-Recall Tradeoff')
    plt.legend()
    plt.grid(True)
    plt.savefig('models/threshold_tuning.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Threshold plot saved")

    # Find threshold where recall >= 0.70
    for thresh, rec, prec in zip(thresholds, recalls[:-1], precisions[:-1]):
        if rec >= 0.70:
            print(f"\n✅ Recommended Threshold: {thresh:.2f}")
            print(f"   Recall at this threshold : {rec:.2f}")
            print(f"   Precision at this threshold: {prec:.2f}")
            break

if __name__ == "__main__":
    df = load_and_clean('data/UCI_Credit_Card.csv')
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, features = split_and_scale(df)

    print("Applying SMOTETomek...")
    X_train_res, y_train_res = apply_smotetomek(X_train, y_train)

    print("\nTraining models...")
    best_model, best_name = train_all(X_train_res, X_test, y_train_res, y_test)

    print("\nTuning decision threshold...")
    tune_threshold(best_model, X_test, y_test)