import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("datasets/cardio.csv", sep=";")

print("\nOriginal dataset shape:", df.shape)


# ============================================================
# 2. AGE CONVERSION
# ============================================================

df["age_years"] = df["age"] / 365.25


# ============================================================
# 3. BMI CALCULATION
# ============================================================

df["height_m"] = df["height"] / 100

df["bmi"] = (
    df["weight"] /
    (df["height_m"] ** 2)
)


# ============================================================
# 4. DATA CLEANING
# ============================================================

before_cleaning = len(df)

df = df[
    (df["height"] >= 120) &
    (df["height"] <= 220) &
    (df["weight"] >= 30) &
    (df["weight"] <= 200) &
    (df["bmi"] >= 12) &
    (df["bmi"] <= 60) &
    (df["ap_hi"] >= 70) &
    (df["ap_hi"] <= 250) &
    (df["ap_lo"] >= 40) &
    (df["ap_lo"] <= 150) &
    (df["ap_hi"] > df["ap_lo"])
].copy()

after_cleaning = len(df)

print("\n========== DATA CLEANING ==========")
print("Records before cleaning:", before_cleaning)
print("Records after cleaning :", after_cleaning)
print("Records removed        :", before_cleaning - after_cleaning)


# ============================================================
# 5. SELECT FEATURES
# ============================================================

features = [
    "age_years",
    "gender",
    "height",
    "weight",
    "bmi",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active"
]

target = "cardio"

X = df[features]
y = df[target]


print("\n========== SELECTED FEATURES ==========")

for feature in features:
    print("-", feature)


# ============================================================
# 6. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records :", len(X_test))


# ============================================================
# 7. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            features
        )
    ]
)


# ============================================================
# 8. DEFINE MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        random_state=42,
        max_iter=5000
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
}


# ============================================================
# 9. TRAIN AND EVALUATE
# ============================================================

results = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    # ROC-AUC score
    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_score = pipeline.decision_function(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_score)

    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc
    }

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)


# ============================================================
# 10. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results).T

print("\n")
print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

print(results_df)


# ============================================================
# 11. SELECT BEST MODEL
# ============================================================

best_model_name = results_df["ROC-AUC"].idxmax()

print("\nBest Model based on ROC-AUC:")
print(best_model_name)


# ============================================================
# 12. TRAIN FINAL MODEL
# ============================================================

best_model = models[best_model_name]

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", best_model)
    ]
)

final_pipeline.fit(X_train, y_train)


# ============================================================
# 13. SAVE FINAL MODEL
# ============================================================

joblib.dump(
    final_pipeline,
    "models/heart_model.pkl"
)

print("\nFinal Heart Disease model saved successfully:")
print("models/heart_model.pkl")