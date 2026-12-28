import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# Paths are relative to this script, so it can be run from any working directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"
sns.set_theme(style="whitegrid")


def make_diabetes_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE, max_iter=5000),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
        ),
    }


def make_heart_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE, max_iter=5000),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
        ),
    }


def make_ckd_models(scale_pos_weight):
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced", random_state=RANDOM_STATE, max_iter=10000
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
            eval_metric="logloss", n_jobs=-1
        ),
    }


def get_scores(pipeline, X):
    """Continuous scores for ROC-AUC and ROC curves, respecting class labels."""
    estimator = pipeline.named_steps["model"]
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)
        classes = list(estimator.classes_)
        positive_index = classes.index(1) if 1 in classes else 1
        return probs[:, positive_index]
    if hasattr(pipeline, "decision_function"):
        scores = np.asarray(pipeline.decision_function(X))
        classes = list(estimator.classes_)
        if scores.ndim == 1 and len(classes) == 2 and classes[1] != 1:
            scores = -scores
        if scores.ndim == 2:
            positive_index = classes.index(1) if 1 in classes else 1
            scores = scores[:, positive_index]
        return scores
    return None


def evaluate_and_plot(disease_name, X_train, X_test, y_train, y_test,
                      preprocessor, models):
    output_dir = RESULTS_DIR / disease_name
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    roc_items = {}

    print("\n" + "=" * 78)
    print(f"{disease_name.replace('_', ' ').upper()} — MODEL EVALUATION")
    print("=" * 78)
    print(f"Training records: {len(X_train)} | Testing records: {len(X_test)}")
    print(f"Test target distribution: {pd.Series(y_test).value_counts().to_dict()}")

    for model_name, estimator in models.items():
        print(f"Evaluating {model_name}...")
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        # Binary metrics use class 1 as the positive class, matching the project's
        # existing compare_all_models.py evaluation logic.
        scores = get_scores(pipeline, X_test)
        auc = roc_auc_score(y_test, scores) if scores is not None else np.nan

        rows.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, pos_label=1, zero_division=0),
            "Recall": recall_score(y_test, predictions, pos_label=1, zero_division=0),
            "F1-score": f1_score(y_test, predictions, pos_label=1, zero_division=0),
            "ROC-AUC": auc,
        })

        # Confusion matrix. Use explicit labels for consistent matrix orientation.
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Predicted 0", "Predicted 1"],
            yticklabels=["Actual 0", "Actual 1"], ax=ax
        )
        ax.set_title(f"{disease_name.replace('_', ' ').title()} — {model_name}")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        fig.tight_layout()
        safe_name = model_name.lower().replace(" ", "_")
        fig.savefig(output_dir / f"{safe_name}_confusion_matrix.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

        if scores is not None:
            fpr, tpr, _ = roc_curve(y_test, scores, pos_label=1)
            roc_items[model_name] = (fpr, tpr, auc)

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "model_metrics.csv", index=False)

    print("\nSCORES (0.0000–1.0000)")
    print(results.to_string(index=False, formatters={
        "Accuracy": "{:.4f}".format,
        "Precision": "{:.4f}".format,
        "Recall": "{:.4f}".format,
        "F1-score": "{:.4f}".format,
        "ROC-AUC": lambda x: "N/A" if pd.isna(x) else f"{x:.4f}",
    }))

    # ROC curves
    if roc_items:
        fig, ax = plt.subplots(figsize=(8, 6.5))
        for model_name, (fpr, tpr, auc) in roc_items.items():
            ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", linewidth=1.2, label="Random classifier")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves — {disease_name.replace('_', ' ').title()}")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Comparative bar graph
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    plot_df = results.set_index("Model")[metric_cols]
    ax = plot_df.plot(kind="bar", figsize=(12, 6), ylim=(0, 1.05), width=0.8)
    ax.set_title(f"Model Performance Comparison — {disease_name.replace('_', ' ').title()}")
    ax.set_xlabel("Machine learning algorithm")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_dir / "performance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved scores and plots to: {output_dir}")
    return results


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------- DIABETES --------------------
    diabetes_path = DATA_DIR / "diabetes.csv"
    diabetes = pd.read_csv(diabetes_path)

    diabetes_features = [
        "age", "gender", "bmi", "waist_to_hip_ratio", "systolic_bp",
        "family_history_diabetes", "physical_activity_minutes_per_week",
        "smoking_status", "glucose_fasting", "glucose_postprandial", "hba1c"
    ]
    diabetes_target = "diagnosed_diabetes"
    X = diabetes[diabetes_features].copy()
    y = diabetes[diabetes_target].copy()
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    diabetes_preprocessor = ColumnTransformer([
        ("num", StandardScaler(), [
            "age", "bmi", "waist_to_hip_ratio", "systolic_bp",
            "family_history_diabetes", "physical_activity_minutes_per_week",
            "glucose_fasting", "glucose_postprandial", "hba1c"
        ]),
        ("cat", encoder, ["gender", "smoking_status"])
    ])

    evaluate_and_plot(
        "diabetes", X_train, X_test, y_train, y_test,
        diabetes_preprocessor, make_diabetes_models()
    )

    # -------------------- HEART DISEASE --------------------
    # This deliberately follows the existing training/heart_model.py and
    # compare_all_models.py, which use cardio.csv with semicolon separator.
    heart_path = DATA_DIR / "cardio.csv"
    heart = pd.read_csv(heart_path, sep=";")
    heart["age_years"] = heart["age"] / 365.25
    heart["height_m"] = heart["height"] / 100
    heart["bmi"] = heart["weight"] / (heart["height_m"] ** 2)

    heart = heart[
        (heart["height"] >= 120) & (heart["height"] <= 220) &
        (heart["weight"] >= 30) & (heart["weight"] <= 200) &
        (heart["bmi"] >= 12) & (heart["bmi"] <= 60) &
        (heart["ap_hi"] >= 70) & (heart["ap_hi"] <= 250) &
        (heart["ap_lo"] >= 40) & (heart["ap_lo"] <= 150) &
        (heart["ap_hi"] > heart["ap_lo"])
    ].copy()

    heart_features = [
        "age_years", "gender", "height", "weight", "bmi", "ap_hi",
        "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"
    ]
    heart_target = "cardio"
    X = heart[heart_features].copy()
    y = heart[heart_target].copy()
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    heart_preprocessor = ColumnTransformer([
        ("num", StandardScaler(), heart_features)
    ])

    evaluate_and_plot(
        "heart_disease", X_train, X_test, y_train, y_test,
        heart_preprocessor, make_heart_models()
    )

    # -------------------- CHRONIC KIDNEY DISEASE --------------------
    ckd_path = DATA_DIR / "ckd.csv"
    ckd = pd.read_csv(ckd_path)
    ckd_features = [
        "Age", "Gender", "BMI", "FamilyHistoryKidneyDisease",
        "FamilyHistoryHypertension", "FamilyHistoryDiabetes",
        "PreviousAcuteKidneyInjury", "UrinaryTractInfections",
        "SystolicBP", "DiastolicBP", "FastingBloodSugar", "HbA1c",
        "SerumCreatinine", "BUNLevels", "GFR", "ProteinInUrine", "ACR",
        "HemoglobinLevels", "Edema"
    ]
    ckd_target = "Diagnosis"
    X = ckd[ckd_features].copy()
    y = ckd[ckd_target].copy()
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    if positives == 0:
        raise ValueError("CKD training split has no positive class (Diagnosis=1).")
    scale_pos_weight = negatives / positives

    ckd_preprocessor = ColumnTransformer([
        ("num", StandardScaler(), ckd_features)
    ])

    evaluate_and_plot(
        "ckd", X_train, X_test, y_train, y_test,
        ckd_preprocessor, make_ckd_models(scale_pos_weight)
    )

    # Combined summary across all diseases
    combined = []
    for disease in ["diabetes", "heart_disease", "ckd"]:
        metrics_file = RESULTS_DIR / disease / "model_metrics.csv"
        if metrics_file.exists():
            df = pd.read_csv(metrics_file)
            df.insert(0, "Disease", disease)
            combined.append(df)
    if combined:
        pd.concat(combined, ignore_index=True).to_csv(
            RESULTS_DIR / "all_disease_model_metrics.csv", index=False
        )
        print(f"\nCombined summary saved to: {RESULTS_DIR / 'all_disease_model_metrics.csv'}")

    print("\nDONE. Scores are calculated on held-out test splits and plots saved at 300 DPI.")
    print("Note: these scores may differ slightly from prior runs if library versions differ.")


if __name__ == "__main__":
    main()
