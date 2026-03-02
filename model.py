import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

print("Loading dataset...")

df = pd.read_csv("dataset.csv")

print("Label distribution:")
print(df["label"].value_counts())

feature_cols = [
    "user_order_freq",
    "cart_value",
    "restaurant_rating",
    "hour",
    "item_popularity",
    "price_ratio"
]

unique_sessions = df["session_id"].unique()
train_cutoff = int(0.8 * len(unique_sessions))

train_sessions = unique_sessions[:train_cutoff]
test_sessions = unique_sessions[train_cutoff:]

train_df = df[df["session_id"].isin(train_sessions)]
test_df = df[df["session_id"].isin(test_sessions)]

X_train = train_df[feature_cols]
y_train = train_df["label"]

X_test = test_df[feature_cols]
y_test = test_df["label"]

print("Training classifier...")

model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31
)

model.fit(X_train, y_train)

# Feature importance
print("\nFeature Importance:")
importances = model.feature_importances_

for f, i in zip(feature_cols, importances):
    print(f"{f}: {i}")

y_pred = model.predict_proba(X_test)[:,1]

auc = roc_auc_score(y_test, y_pred)

print("AUC Score:", round(auc, 4))

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Convert probabilities to binary predictions
y_pred_label = (y_pred > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred_label)
precision = precision_score(y_test, y_pred_label)
recall = recall_score(y_test, y_pred_label)
f1 = f1_score(y_test, y_pred_label)

print("\n= FINAL MODEL PERFORMANCE")
print("AUC:", round(auc, 4))
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_label))

import joblib

joblib.dump(model, "lightgbm_model.pkl")
print("Model saved successfully")