import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

print("🔄 Loading data...")

df = pd.read_csv("final_data.csv")

drug_cols = ['M01AB','M01AE','N02BA','N02BE','N05B','N05C','R03','R06']

models = {}

print("🚀 Training models...")

for drug in drug_cols:

    print(f"\n🔹 Training {drug}...")

    # -------------------
    # CREATE FEATURES
    # -------------------
    df[f'{drug}_lag1'] = df[drug].shift(1)
    df[f'{drug}_lag7'] = df[drug].shift(7)

    df['month'] = pd.to_datetime(df['datum']).dt.month
    df['weekday'] = pd.to_datetime(df['datum']).dt.weekday

    df_temp = df.dropna()

    # -------------------
    # FEATURES (IMPORTANT)
    # -------------------
    features = [
        f'{drug}_lag1',
        f'{drug}_lag7',
        'month',
        'weekday'
    ]

    X = df_temp[features]

    # -------------------
    # TARGET (IMPROVED)
    # -------------------
    rolling_mean = df_temp[drug].rolling(7).mean()
    y = (df_temp[drug] > 1.1 * rolling_mean).astype(int)

    y = y.fillna(0)

    # -------------------
    # TRAIN TEST SPLIT
    # -------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # -------------------
    # MODEL
    # -------------------
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8
    )

    model.fit(X_train, y_train)

    # -------------------
    # EVALUATION
    # -------------------
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n📊 {drug} PERFORMANCE")
    print(f"Accuracy : {acc:.2f}")
    print(f"Precision: {prec:.2f}")
    print(f"Recall   : {rec:.2f}")
    print(f"F1 Score : {f1:.2f}")
    print("Confusion Matrix:")
    print(cm)

    # -------------------
    # ROC + AUC
    # -------------------
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"AUC Score: {roc_auc:.2f}")

    # Save ROC plot
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {drug}")
    plt.legend()

    plt.savefig(f"{drug}_roc.png")
    plt.close()

    models[drug] = model

# -------------------
# SAVE MODELS
# -------------------
pickle.dump(models, open("drug_models.pkl", "wb"))

print("\n✅ All models trained & saved successfully!")