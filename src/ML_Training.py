# ==========================================================
# MovieIQ - Predictive Analytics on Film Success
# Stage 4: Predictive Modelling - Random Forest
# File: ML_Training.py
# ==========================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


print("=" * 60)
print("MOVIEIQ - RANDOM FOREST MODEL TRAINING")
print("=" * 60)


# 2. DEFINE PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT /
    "data" /
    "processed" /
    "movies_cleaned.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

ASSETS_DIR = PROJECT_ROOT / "assets"

MODEL_DIR.mkdir(exist_ok=True)

ASSETS_DIR.mkdir(exist_ok=True)


# 3. LOAD CLEANED DATASET

print("\n1. LOADING DATASET")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")

print("Dataset shape:", df.shape)


# 4. VERIFY REQUIRED COLUMNS

required_columns = [
    "budget",
    "runtime",
    "genres",
    "success"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nRequired columns verified.")


# 5. SELECT FEATURES AND TARGET

print("\n2. FEATURE SELECTION")

X = df[["budget", "runtime"]].copy()

y = df["success"].astype(int)

print("Selected numerical features:")
print(["budget", "runtime"])

print("Target variable: success")


# 6. ENCODE GENRES

print("\n3. GENRE ENCODING")

genre_encoded = pd.get_dummies(
    df["genres"].fillna("Unknown"),
    prefix="genre",
    dtype=int
)

X = pd.concat(
    [X, genre_encoded],
    axis=1
)

print("Genre encoding completed.")

print("Number of encoded genre features:",
      genre_encoded.shape[1])

print("Final feature matrix shape:", X.shape)


# 7. TRAIN-TEST SPLIT

print("\n4. TRAIN-TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))

print("Testing records:", len(X_test))


# 8. TRAIN RANDOM FOREST

print("\n5. RANDOM FOREST TRAINING")

rf_model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("Random Forest training completed.")


# 9. GENERATE PREDICTIONS

print("\n6. GENERATING PREDICTIONS")

y_pred = rf_model.predict(X_test)

y_probability = rf_model.predict_proba(X_test)[:, 1]

print("Predictions generated successfully.")


# 10. MODEL EVALUATION

print("\n7. MODEL EVALUATION")

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

print("\nMODEL PERFORMANCE")

print(f"Accuracy: {accuracy:.4f}")

print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall: {recall:.4f}")

print(f"F1 Score: {f1:.4f}")

print(f"ROC-AUC: {roc_auc:.4f}")


# 11. CONFUSION MATRIX

print("\n8. CONFUSION MATRIX")

cm = confusion_matrix(y_test, y_pred)

print(cm)

fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Unsuccessful", "Successful"]
).plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

ax.set_title("MovieIQ - Random Forest Confusion Matrix")

plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "random_forest_confusion_matrix_script.png",
    dpi=300
)

plt.close()


# 12. CLASSIFICATION REPORT

print("\n9. CLASSIFICATION REPORT")

report = classification_report(
    y_test,
    y_pred,
    target_names=["Unsuccessful", "Successful"],
    zero_division=0
)

print(report)


# 13. BASELINE MODEL COMPARISON

print("\n10. BASELINE COMPARISON")

baseline_model = DummyClassifier(
    strategy="most_frequent"
)

baseline_model.fit(X_train, y_train)

baseline_pred = baseline_model.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_pred
)

baseline_balanced_accuracy = balanced_accuracy_score(
    y_test,
    baseline_pred
)

print("Baseline Accuracy:", baseline_accuracy)

print(
    "Baseline Balanced Accuracy:",
    baseline_balanced_accuracy
)


# 14. FEATURE IMPORTANCE

print("\n11. FEATURE IMPORTANCE")

feature_importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": rf_model.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.to_string(index=False))


# Save feature importance chart

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax.invert_yaxis()

ax.set_title("MovieIQ - Random Forest Feature Importance")

ax.set_xlabel("Importance Score")

ax.set_ylabel("Features")

plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "random_forest_feature_importance_script.png",
    dpi=300
)

plt.close()


# 15. SAVE TRAINED MODEL

print("\n12. SAVING TRAINED MODEL")

model_path = (
    MODEL_DIR /
    "movieiq_random_forest_reproducible.joblib"
)

joblib.dump(
    rf_model,
    model_path
)

print("Model saved:", model_path.name)


# 16. SAVE MODEL METADATA

metadata = {

    "project": "MovieIQ",

    "algorithm": "Random Forest Classifier",

    "n_estimators": 300,

    "class_weight": "balanced",

    "random_state": 42,

    "training_records": len(X_train),

    "testing_records": len(X_test),

    "number_of_features": X.shape[1],

    "features": X.columns.tolist(),

    "target": "success",

    "accuracy": float(accuracy),

    "balanced_accuracy": float(balanced_accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "roc_auc": float(roc_auc)

}

metadata_path = MODEL_DIR / "reproducible_model_metadata.json"

with open(metadata_path, "w") as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

print("Model metadata saved.")


# 17. FINAL VERIFICATION

print("\n13. FINAL FILE VERIFICATION")

print("Model exists:", model_path.exists())

print("Metadata exists:", metadata_path.exists())

print(
    "Confusion matrix chart exists:",
    (ASSETS_DIR / "random_forest_confusion_matrix_script.png").exists()
)

print(
    "Feature importance chart exists:",
    (ASSETS_DIR / "random_forest_feature_importance_script.png").exists()
)


print("\n" + "=" * 60)

print("MOVIEIQ - ML TRAINING COMPLETED SUCCESSFULLY")

print("=" * 60)