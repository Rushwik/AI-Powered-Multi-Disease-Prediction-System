import warnings
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


# ============================================================
# COMMON EVALUATION FUNCTION
# ============================================================

def evaluate_dataset(name, df, features, target, preprocessor, models):

    print("\n" + "=" * 75)
    print(f"{name.upper()} MODEL COMPARISON")
    print("=" * 75)

    X = df[features].copy()
    y = df[target].copy()

    # Remove rows with missing target values
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if y.nunique() != 2:
        raise ValueError(
            f"{name}: Expected a binary target, "
            f"but found {y.nunique()} unique target values."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    results = []

    for model_name, model in models.items():

        print(f"Evaluating {name} - {model_name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        # Calculate ROC-AUC using scores rather than class predictions
        if hasattr(pipeline, "predict_proba"):
            scores = pipeline.predict_proba(X_test)[:, 1]

        elif hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(X_test)

        else:
            scores = predictions

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1-score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, scores)
        })

    results_df = pd.DataFrame(results)

    # Display scores to four decimal places
    print("\n")
    print(
        results_df.to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1-score": "{:.4f}".format,
                "ROC-AUC": "{:.4f}".format
            }
        )
    )

    return results_df


# ============================================================
# 1. DIABETES PREDICTION
# ============================================================

diabetes = pd.read_csv("datasets/diabetes.csv")

diabetes_features = [
    "age",
    "gender",
    "bmi",
    "waist_to_hip_ratio",
    "systolic_bp",
    "family_history_diabetes",
    "physical_activity_minutes_per_week",
    "smoking_status",
    "glucose_fasting",
    "glucose_postprandial",
    "hba1c"
]

diabetes_target = "diagnosed_diabetes"

diabetes_numeric = [
    "age",
    "bmi",
    "waist_to_hip_ratio",
    "systolic_bp",
    "family_history_diabetes",
    "physical_activity_minutes_per_week",
    "glucose_fasting",
    "glucose_postprandial",
    "hba1c"
]

diabetes_categorical = [
    "gender",
    "smoking_status"
]

# Support different scikit-learn versions
try:
    diabetes_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )
except TypeError:
    diabetes_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=False
    )

diabetes_preprocessor = ColumnTransformer([
    ("num", StandardScaler(), diabetes_numeric),
    ("cat", diabetes_encoder, diabetes_categorical)
])

diabetes_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=5000
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1
    )
}

diabetes_results = evaluate_dataset(
    "Diabetes",
    diabetes,
    diabetes_features,
    diabetes_target,
    diabetes_preprocessor,
    diabetes_models
)


# ============================================================
# 2. HEART DISEASE PREDICTION
# ============================================================

heart = pd.read_csv(
    "datasets/cardio.csv",
    sep=";"
)

# Feature engineering
heart["age_years"] = heart["age"] / 365.25
heart["height_m"] = heart["height"] / 100

heart["bmi"] = (
    heart["weight"] /
    (heart["height_m"] ** 2)
)

# Remove invalid records, following the original training logic
heart = heart[
    (heart["height"] >= 120) &
    (heart["height"] <= 220) &
    (heart["weight"] >= 30) &
    (heart["weight"] <= 200) &
    (heart["bmi"] >= 12) &
    (heart["bmi"] <= 60) &
    (heart["ap_hi"] >= 70) &
    (heart["ap_hi"] <= 250) &
    (heart["ap_lo"] >= 40) &
    (heart["ap_lo"] <= 150) &
    (heart["ap_hi"] > heart["ap_lo"])
].copy()

heart_features = [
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

heart_target = "cardio"

heart_preprocessor = ColumnTransformer([
    ("num", StandardScaler(), heart_features)
])

heart_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=5000
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1
    )
}

heart_results = evaluate_dataset(
    "Heart Disease",
    heart,
    heart_features,
    heart_target,
    heart_preprocessor,
    heart_models
)


# ============================================================
# 3. CHRONIC KIDNEY DISEASE (CKD) PREDICTION
# ============================================================

ckd = pd.read_csv("datasets/ckd.csv")

ckd_features = [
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

ckd_target = "Diagnosis"

ckd_preprocessor = ColumnTransformer([
    ("num", StandardScaler(), ckd_features)
])

ckd_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=10000
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1
    )
}

# Split CKD data first so XGBoost class weight uses training data only
X_ckd = ckd[ckd_features].copy()
y_ckd = ckd[ckd_target].copy()

valid_ckd = y_ckd.notna()
X_ckd = X_ckd.loc[valid_ckd]
y_ckd = y_ckd.loc[valid_ckd]

X_train_ckd, X_test_ckd, y_train_ckd, y_test_ckd = train_test_split(
    X_ckd,
    y_ckd,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_ckd
)

# Set the class weight using the training split.
# This matches the original formula in your CKD training script.
negative_count = (y_train_ckd == 0).sum()
positive_count = (y_train_ckd == 1).sum()

ckd_models["XGBoost"].set_params(
    scale_pos_weight=negative_count / max(positive_count, 1)
)

# Evaluate CKD using the same split used to calculate the class weight
def evaluate_ckd_models():

    print("\n" + "=" * 75)
    print("CHRONIC KIDNEY DISEASE (CKD) MODEL COMPARISON")
    print("=" * 75)

    results = []

    for model_name, model in ckd_models.items():

        print(f"Evaluating CKD - {model_name}...")

        pipeline = Pipeline([
            ("preprocessor", ckd_preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train_ckd, y_train_ckd)

        predictions = pipeline.predict(X_test_ckd)

        if hasattr(pipeline, "predict_proba"):
            scores = pipeline.predict_proba(X_test_ckd)[:, 1]

        elif hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(X_test_ckd)

        else:
            scores = predictions

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test_ckd, predictions),
            "Precision": precision_score(
                y_test_ckd, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test_ckd, predictions, zero_division=0
            ),
            "F1-score": f1_score(
                y_test_ckd, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test_ckd, scores)
        })

    results_df = pd.DataFrame(results)

    print("\n")
    print(
        results_df.to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1-score": "{:.4f}".format,
                "ROC-AUC": "{:.4f}".format
            }
        )
    )

    return results_df


ckd_results = evaluate_ckd_models()


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 75)
print("ALL THREE DATASETS EVALUATED SUCCESSFULLY")
print("No existing .pkl model files were saved or overwritten.")
print("=" * 75)