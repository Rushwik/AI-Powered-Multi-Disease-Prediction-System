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

df = pd.read_csv("datasets/ckd.csv")

print("\nOriginal dataset shape:", df.shape)


# ============================================================
# 2. SELECT FEATURES
# ============================================================

features = [
    "Age",
    "Gender",
    "BMI",
    "FamilyHistoryKidneyDisease",
    "FamilyHistoryHypertension",
    "FamilyHistoryDiabetes",
    "PreviousAcuteKidneyInjury",
    "UrinaryTractInfections",
    "SystolicBP",
    "DiastolicBP",
    "FastingBloodSugar",
    "HbA1c",
    "SerumCreatinine",
    "BUNLevels",
    "GFR",
    "ProteinInUrine",
    "ACR",
    "HemoglobinLevels",
    "Edema"
]

target = "Diagnosis"

X = df[features]
y = df[target]


print("\n========== SELECTED FEATURES ==========")

for feature in features:
    print("-", feature)


# ============================================================
# 3. CHECK TARGET DISTRIBUTION
# ============================================================

print("\n========== TARGET DISTRIBUTION ==========")
print(y.value_counts())

print("\n========== TARGET PERCENTAGE ==========")
print(y.value_counts(normalize=True) * 100)


# ============================================================
# 4. TRAIN-TEST SPLIT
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
# 5. PREPROCESSING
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
# 6. CALCULATE XGBOOST CLASS WEIGHT
# ============================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nXGBoost scale_pos_weight:", scale_pos_weight)


# ============================================================
# 7. DEFINE MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=10000
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
}


# ============================================================
# 8. TRAIN AND EVALUATE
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
        y_score
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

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
# 9. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results).T

print("\n")
print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

print(results_df)


# ============================================================
# 10. SELECT BEST MODEL
# ============================================================

best_model_name = results_df["ROC-AUC"].idxmax()

print("\nBest Model based on ROC-AUC:")
print(best_model_name)


# ============================================================
# 11. TRAIN FINAL MODEL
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
# 12. SAVE FINAL MODEL
# ============================================================

joblib.dump(
    final_pipeline,
    "models/ckd_model.pkl"
)

print("\nFinal CKD model saved successfully:")
print("models/ckd_model.pkl")