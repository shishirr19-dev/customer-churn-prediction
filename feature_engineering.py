from __future__ import annotations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "Customer_Churn_Train.csv"
TEST_PATH = BASE_DIR / "Customer_Churn_Test_no_labels.csv"
TRAIN_OUTPUT_PATH = BASE_DIR / "feature_engineered_train.csv"
TEST_OUTPUT_PATH = BASE_DIR / "feature_engineered_test.csv"
LINEAR_CORRELATION_OUTPUT_PATH = BASE_DIR / "linear_correlation.csv"


RATE_MAP = {
    "day": {"charge": 0.17, "avg_call_duration": 1.886},
    "eve": {"charge": 0.085, "avg_call_duration": 2.079},
    "night": {"charge": 0.045, "avg_call_duration": 2.139},
    "intl": {"charge": 0.27, "avg_call_duration": 2.98},
}

NUMERIC_COLUMNS = [
    "account_length",
    "area_code",
    "number_vmail_messages",
    "total_day_minutes",
    "total_day_calls",
    "total_day_charge",
    "total_eve_minutes",
    "total_eve_calls",
    "total_eve_charge",
    "total_night_minutes",

    "total_night_calls",
    "total_night_charge",
    "total_intl_minutes",
    "total_intl_calls",
    "total_intl_charge",
    "number_customer_service_calls",
]

LINEAR_CORRELATION_COLUMNS = [
    "account_length",
    "area_code",
    "international_plan",
    "voice_mail_plan",
    "number_vmail_messages",
    "total_day_minutes",
    "total_day_calls",
    "total_day_charge",
    "total_eve_minutes",
    "total_eve_calls",
    "total_eve_charge",
    "total_night_minutes",
    "total_night_calls",
    "total_night_charge",
    "total_intl_minutes",
    "total_intl_calls",
    "total_intl_charge",
    "number_customer_service_calls",
    "churn",
]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator.divide(denominator.replace(0, np.nan))
    return result.replace([np.inf, -np.inf], np.nan)


def _fill_from_partner(df: pd.DataFrame, target: str, partner: str, multiplier: float) -> None:
    missing_mask = df[target].isna() & df[partner].notna()
    df.loc[missing_mask, target] = df.loc[missing_mask, partner] * multiplier


def _build_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for bucket in RATE_MAP:
        minutes_col = f"total_{bucket}_minutes"
        calls_col = f"total_{bucket}_calls"
        charge_col = f"total_{bucket}_charge"

        df[f"ChargePerMinPer{bucket.title()}"] = _safe_divide(df[charge_col], df[minutes_col])
        df[f"AvgCallDuationrPer{bucket.title()}"] = _safe_divide(df[minutes_col], df[calls_col])

    return df


def _repair_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "state" in df.columns:
        df["state"] = df["state"].fillna("Unknown")

    if "number_vmail_messages" in df.columns:
        df["number_vmail_messages"] = df["number_vmail_messages"].fillna(0)

    if "voice_mail_plan" in df.columns:
        plan_missing = df["voice_mail_plan"].isna()
        has_mail_messages = df["number_vmail_messages"].fillna(0).gt(0)
        df.loc[plan_missing & has_mail_messages, "voice_mail_plan"] = "yes"
        df.loc[plan_missing & ~has_mail_messages, "voice_mail_plan"] = "no"

    for bucket, config in RATE_MAP.items():
        minutes_col = f"total_{bucket}_minutes"
        calls_col = f"total_{bucket}_calls"
        charge_col = f"total_{bucket}_charge"

        _fill_from_partner(df, charge_col, minutes_col, config["charge"])
        _fill_from_partner(df, minutes_col, charge_col, 1.0 / config["charge"])
        _fill_from_partner(df, calls_col, minutes_col, 1.0 / config["avg_call_duration"])

    numeric_columns = [column for column in NUMERIC_COLUMNS if column in df.columns]
    for column in numeric_columns:
        if df[column].isna().any():
            df[column] = df[column].fillna(df[column].median())

    categorical_columns = [
        column
        for column in df.columns
        if column not in numeric_columns and column not in {"churn"}
    ]
    for column in categorical_columns:
        if df[column].dtype == object or str(df[column].dtype).startswith("string"):
            if df[column].isna().any():
                mode = df[column].mode(dropna=True)
                fill_value = mode.iloc[0] if not mode.empty else "Unknown"
                df[column] = df[column].fillna(fill_value)

    return df


def engineer_features(df: pd.DataFrame, drop_state: bool = True) -> pd.DataFrame:
    cleaned = _repair_missing_values(df)
    cleaned = _build_derived_columns(cleaned)

    if drop_state and "state" in cleaned.columns:
        cleaned = cleaned.drop(columns=["state"])

    return cleaned


def compute_linear_correlation(df: pd.DataFrame) -> pd.DataFrame:
    correlation_frame = df.copy()

    for column in ["international_plan", "voice_mail_plan"]:
        if column in correlation_frame.columns:
            correlation_frame[column] = (
                correlation_frame[column]
                .astype("string")
                .str.lower()
                .map({"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0})
            )

    if "churn" in correlation_frame.columns:
        correlation_frame["churn"] = pd.to_numeric(correlation_frame["churn"], errors="coerce")

    selected_columns = [column for column in LINEAR_CORRELATION_COLUMNS if column in correlation_frame.columns]
    numeric_frame = correlation_frame[selected_columns].apply(pd.to_numeric, errors="coerce")
    correlation_matrix = numeric_frame.corr(method="pearson")

    correlation_matrix.to_csv(LINEAR_CORRELATION_OUTPUT_PATH)
    return correlation_matrix


def show_correlation_matrix_popup(correlation_matrix: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(14, 10))
    color_mesh = axis.imshow(correlation_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)

    axis.set_xticks(range(len(correlation_matrix.columns)))
    axis.set_yticks(range(len(correlation_matrix.index)))
    axis.set_xticklabels(correlation_matrix.columns, rotation=45, ha="right")
    axis.set_yticklabels(correlation_matrix.index)
    axis.set_title("Linear Correlation Matrix")

    for row_index in range(len(correlation_matrix.index)):
        for column_index in range(len(correlation_matrix.columns)):
            value = correlation_matrix.iloc[row_index, column_index]
            if pd.notna(value):
                axis.text(column_index, row_index, f"{value:.2f}", ha="center", va="center", color="black", fontsize=8)

    figure.colorbar(color_mesh, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    plt.show()


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    engineered_train = engineer_features(train_df, drop_state=True)
    engineered_test = engineer_features(test_df, drop_state=True)
    correlation_matrix = compute_linear_correlation(engineered_train)

    engineered_train.to_csv(TRAIN_OUTPUT_PATH, index=False)
    engineered_test.to_csv(TEST_OUTPUT_PATH, index=False)

    print(f"Saved: {TRAIN_OUTPUT_PATH}")
    print(f"Saved: {TEST_OUTPUT_PATH}")
    print(f"Saved: {LINEAR_CORRELATION_OUTPUT_PATH}")
    if "churn" in correlation_matrix.columns:
        churn_correlations = correlation_matrix["churn"].drop(labels=["churn"]).sort_values(key=lambda series: series.abs(), ascending=False)
        print("Top correlations with churn:")
        print(churn_correlations.head(10).to_string())
    show_correlation_matrix_popup(correlation_matrix)


if __name__ == "__main__":
    main()