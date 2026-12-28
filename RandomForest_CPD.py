from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "Customer_Churn_Train.csv"
TEST_PATH = BASE_DIR / "Customer_Churn_Test_no_labels.csv"
PREDICTION_OUTPUT_PATH = BASE_DIR / "Churn_Prediction_RandomForest.csv"
ROC_OUTPUT_PATH = BASE_DIR / "RandomForest_ROC.png"
CONFUSION_MATRIX_OUTPUT_PATH = BASE_DIR / "RandomForest_ConfusionMatrix.png"

# KNIME Table Partitioner seed (reduced to 32-bit range for sklearn)
PARTITIONER_SEED = 1678807467440 % (2**32 - 1)
RF_SEED = 1762142294375 % (2**32 - 1)

RATE_MAP = {
    "day": {"charge": 0.17, "avg_call_duration": 1.886},
    "eve": {"charge": 0.085, "avg_call_duration": 2.079},
    "night": {"charge": 0.045, "avg_call_duration": 2.139},
    "intl": {"charge": 0.27, "avg_call_duration": 2.98},
}

# Final modeling columns in the workflow branch ending at CSV Writer (#73)
FEATURE_COLUMNS = [
    "international_plan",
    "voice_mail_plan",
    "number_vmail_messages",
    "total_day_minutes",
    "total_day_calls",
    "total_day_charge",
    "total_eve_minutes",
    "total_eve_charge",
    "total_night_minutes",
    "total_night_calls",
    "total_night_charge",
    "total_intl_minutes",
    "total_intl_calls",
    "total_intl_charge",
    "number_customer_service_calls",
]


def _fill_from_partner(df: pd.DataFrame, target: str, partner: str, multiplier: float) -> None:
    mask = df[target].isna() & df[partner].notna()
    df.loc[mask, target] = df.loc[mask, partner] * multiplier


def apply_knime_expression_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """Replicates Expression node (#124) missing-value repair formulas."""
    repaired = df.copy()

    for bucket, config in RATE_MAP.items():
        minutes_col = f"total_{bucket}_minutes"
        calls_col = f"total_{bucket}_calls"
        charge_col = f"total_{bucket}_charge"

        _fill_from_partner(repaired, charge_col, minutes_col, config["charge"])
        _fill_from_partner(repaired, minutes_col, charge_col, 1.0 / config["charge"])
        _fill_from_partner(repaired, calls_col, minutes_col, 1.0 / config["avg_call_duration"])

    return repaired


def apply_missing_value_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Replicates Missing Value nodes with state='Unknown' and median/mode defaults."""
    out = df.copy()

    if "state" in out.columns:
        out["state"] = out["state"].fillna("Unknown")

    # Numeric columns: median imputation (KNIME default in this workflow)
    numeric_columns = out.select_dtypes(include=[np.number]).columns.tolist()
    for column in numeric_columns:
        if out[column].isna().any():
            out[column] = out[column].fillna(out[column].median())

    # String/categorical columns: mode imputation
    categorical_columns = [col for col in out.columns if col not in numeric_columns]
    for column in categorical_columns:
        if out[column].isna().any():
            mode_values = out[column].mode(dropna=True)
            fallback = mode_values.iloc[0] if not mode_values.empty else "Unknown"
            out[column] = out[column].fillna(fallback)

    return out


def encode_binary_plan_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Replicates Rule Engine nodes converting yes/no to 1/0."""
    out = df.copy()
    yes_no_map = {"yes": 1, "no": 0}

    for column in ["international_plan", "voice_mail_plan"]:
        if column in out.columns:
            out[column] = (
                out[column]
                .astype("string")
                .str.lower()
                .map(yes_no_map)
                .fillna(0)
                .astype(int)
            )

    return out


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = apply_knime_expression_fixes(df)
    out = apply_missing_value_rules(out)
    out = encode_binary_plan_columns(out)
    return out


def _show_or_save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save a figure to disk using a non-interactive backend."""
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved figure: {output_path}")
    plt.close(fig)


def plot_roc_curve_from_knime_columns(
    validation_table: pd.DataFrame,
    class_column: str = "churn",
    positive_class_column: str = "P(churn=1.0)",
) -> None:
    y_true = pd.to_numeric(validation_table[class_column], errors="coerce").astype(int)
    positive_class_prob = pd.to_numeric(validation_table[positive_class_column], errors="coerce").to_numpy()

    fpr, tpr, thresholds = roc_curve(y_true, positive_class_prob)
    roc_auc = auc(fpr, tpr)

    # Remove the synthetic inf threshold so markers/labels are meaningful.
    finite_mask = np.isfinite(thresholds)
    fpr_plot = fpr[finite_mask]
    tpr_plot = tpr[finite_mask]
    thr_plot = thresholds[finite_mask]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.step(fpr_plot, tpr_plot, where="post", color="#1f77b4", lw=2.2, label="ROC")
    ax.fill_between(fpr_plot, tpr_plot, step="post", alpha=0.12, color="#1f77b4")
    ax.plot([0, 1], [0, 1], color="#666666", lw=1.4, linestyle="--", label="Random baseline")

    # Threshold markers, similar to interactive point markers in legacy ROC visuals.
    if len(fpr_plot) > 0:
        marker_count = min(10, len(fpr_plot))
        marker_idx = np.unique(np.linspace(0, len(fpr_plot) - 1, marker_count, dtype=int))
        ax.scatter(
            fpr_plot[marker_idx],
            tpr_plot[marker_idx],
            s=36,
            facecolor="white",
            edgecolor="#1f77b4",
            linewidth=1.1,
            zorder=4,
            label="Threshold points",
        )

        for i in marker_idx:
            ax.annotate(
                f"{thr_plot[i]:.2f}",
                (fpr_plot[i], tpr_plot[i]),
                textcoords="offset points",
                xytext=(5, -10),
                fontsize=7,
                color="#1f77b4",
            )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        f"ROC Curve (KNIME Legacy Style) - Random Forest\nClass column: {class_column} | Positive class: {positive_class_column}",
        fontsize=12,
    )
    ax.text(
        0.62,
        0.08,
        f"AUC = {roc_auc:.4f}",
        transform=ax.transAxes,
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#1f77b4"},
    )
    ax.grid(True, linestyle=":", color="#9e9e9e", alpha=0.8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _show_or_save_figure(fig, ROC_OUTPUT_PATH)


def plot_confusion_matrix_from_knime_columns(validation_table: pd.DataFrame) -> None:
    """
    KNIME-like confusion matrix from a two-column input table:
    - first column: churn (actual)
    - second column: Predict(churn) (predicted)
    """
    actual_col = "churn"
    predicted_col = "Predict(churn)"
    actual_values = pd.to_numeric(validation_table[actual_col], errors="coerce").astype(int)
    predicted_values = pd.to_numeric(validation_table[predicted_col], errors="coerce").astype(int)
    accuracy = accuracy_score(actual_values, predicted_values)
    error_rate = 1.0 - accuracy

    cm_table = pd.crosstab(
        actual_values,
        predicted_values,
        rownames=[actual_col],
        colnames=[predicted_col],
        dropna=False,
    )
    cm_table = cm_table.reindex(index=[0, 1], columns=[0, 1], fill_value=0)

    print("KNIME-style Confusion Matrix (rows=actual churn, cols=Predict(churn)):")
    print(cm_table.to_string())
    print(f"Accuracy: {accuracy:.6f} | Error: {error_rate:.6f}")

    display = ConfusionMatrixDisplay(confusion_matrix=cm_table.values, display_labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(
        "Confusion Matrix - Random Forest"
        f"\nAccuracy: {accuracy:.4f}   Error: {error_rate:.4f}"
    )
    ax.set_xlabel("Predict(churn)")
    ax.set_ylabel("churn")
    plt.tight_layout()
    _show_or_save_figure(fig, CONFUSION_MATRIX_OUTPUT_PATH)


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    train_df = preprocess_dataframe(train_df)
    test_df = preprocess_dataframe(test_df)

    # Mirror KNIME Column Filter nodes
    x_all = train_df[FEATURE_COLUMNS].copy()
    y_all = pd.to_numeric(train_df["churn"], errors="coerce").astype(int)
    x_test_external = test_df[FEATURE_COLUMNS].copy()

    # Mirror KNIME Normalizer (MINMAX 0..1)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    x_all_scaled = scaler.fit_transform(x_all)
    x_test_external_scaled = scaler.transform(x_test_external)

    # Mirror KNIME Table Partitioner (70/30 stratified)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_all_scaled,
        y_all,
        test_size=0.30,
        random_state=PARTITIONER_SEED,
        stratify=y_all,
    )

    # Mirror KNIME SMOTE (kNN=2, oversample_equal)
    smote = SMOTE(k_neighbors=2, sampling_strategy="auto", random_state=RF_SEED)
    x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

    # Mirror KNIME Random Forest Learner (#61)
    model = RandomForestClassifier(
        n_estimators=100,
        criterion="entropy",  # closest sklearn equivalent to KNIME information gain ratio family
        max_features="sqrt",
        bootstrap=True,
        random_state=RF_SEED,
        n_jobs=-1,
    )
    model.fit(x_train_smote, y_train_smote)

    valid_predictions = model.predict(x_valid)
    valid_probability_matrix = model.predict_proba(x_valid)
    valid_accuracy = accuracy_score(y_valid, valid_predictions)
    validation_table = pd.DataFrame({
        "churn": pd.Series(y_valid).astype(int).to_numpy(),
        "Predict(churn)": valid_predictions.astype(int),
        "P(churn=0.0)": valid_probability_matrix[:, 0],
        "P(churn=1.0)": valid_probability_matrix[:, 1],
    })

    print(f"Validation Accuracy: {valid_accuracy:.6f}")
    print("Validation Classification Report:")
    print(classification_report(y_valid, valid_predictions))
    plot_confusion_matrix_from_knime_columns(validation_table)
    plot_roc_curve_from_knime_columns(
        validation_table,
        class_column="churn",
        positive_class_column="P(churn=1.0)",
    )

    # Mirror Random Forest Predictor + Column Filter + Column Auto Type Cast + CSV Writer
    external_predictions = model.predict(x_test_external_scaled).astype(int)
    prediction_df = pd.DataFrame({"Prediction (churn)": external_predictions})
    prediction_df.to_csv(PREDICTION_OUTPUT_PATH, index=False)

    print(f"Saved: {PREDICTION_OUTPUT_PATH}")


if __name__ == "__main__":
    main()