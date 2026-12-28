"""Check the data preparation and the files produced by each script."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd

import DecisionTree_CPD as decision_tree
import RandomForest_CPD as random_forest
import feature_engineering


ROOT = Path(__file__).resolve().parents[1]
TEST_DATA = pd.read_csv(ROOT / "Customer_Churn_Test_no_labels.csv")


class DataPreparationTests(unittest.TestCase):
    def test_models_repair_missing_charge_without_changing_input(self):
        sample = pd.read_csv(ROOT / "Customer_Churn_Train.csv").head(2).copy()
        sample.loc[0, "total_day_minutes"] = 100.0
        sample.loc[0, "total_day_charge"] = np.nan
        minutes = sample.loc[0, "total_day_minutes"]

        for model in (decision_tree, random_forest):
            with self.subTest(model=model.__name__):
                clean = model.preprocess_dataframe(sample)
                self.assertAlmostEqual(clean.loc[0, "total_day_charge"], minutes * 0.17)
                self.assertTrue(pd.isna(sample.loc[0, "total_day_charge"]))

    def test_models_fill_missing_features_and_encode_plans(self):
        sample = pd.read_csv(ROOT / "Customer_Churn_Train.csv").head(100)

        for model in (decision_tree, random_forest):
            with self.subTest(model=model.__name__):
                clean = model.preprocess_dataframe(sample)
                self.assertFalse(clean[model.FEATURE_COLUMNS].isna().any().any())
                for plan in ("international_plan", "voice_mail_plan"):
                    self.assertTrue(clean[plan].isin([0, 1]).all())

    def test_feature_engineering_handles_zero_minutes_and_calls(self):
        sample = pd.read_csv(ROOT / "Customer_Churn_Train.csv").head(3).copy()
        sample.loc[0, ["total_day_minutes", "total_day_calls", "total_day_charge"]] = 0

        result = feature_engineering.engineer_features(sample)

        self.assertTrue(pd.isna(result.loc[0, "ChargePerMinPerDay"]))
        self.assertTrue(pd.isna(result.loc[0, "AvgCallDuationrPerDay"]))
        self.assertIn("state", sample.columns)
        self.assertNotIn("state", result.columns)

    def test_decision_tree_balancing_keeps_equal_class_counts(self):
        column_count = len(decision_tree.FEATURE_COLUMNS)
        features = np.arange(12 * column_count).reshape(12, column_count)
        labels = pd.Series([0] * 9 + [1] * 3)

        balanced_features, balanced_labels = decision_tree.equal_size_sample_training_data(
            features, labels
        )

        self.assertEqual(balanced_features.shape, (6, column_count))
        self.assertEqual(np.bincount(balanced_labels).tolist(), [3, 3])


class ScriptOutputTests(unittest.TestCase):
    def test_feature_script_writes_processed_data_and_correlations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            paths = {
                "TRAIN_OUTPUT_PATH": folder / "train.csv",
                "TEST_OUTPUT_PATH": folder / "test.csv",
                "LINEAR_CORRELATION_OUTPUT_PATH": folder / "correlations.csv",
            }
            with patch.multiple(feature_engineering, **paths):
                with patch.object(feature_engineering, "show_correlation_matrix_popup") as chart:
                    feature_engineering.main()

            train = pd.read_csv(paths["TRAIN_OUTPUT_PATH"])
            test = pd.read_csv(paths["TEST_OUTPUT_PATH"])
            correlations = pd.read_csv(paths["LINEAR_CORRELATION_OUTPUT_PATH"], index_col=0)
            self.assertEqual(len(train), len(pd.read_csv(ROOT / "Customer_Churn_Train.csv")))
            self.assertEqual(len(test), len(TEST_DATA))
            self.assertIn("ChargePerMinPerDay", train.columns)
            self.assertEqual(correlations.shape[0], correlations.shape[1])
            self.assertIn("churn", correlations.columns)
            chart.assert_called_once()

    def test_models_write_one_prediction_per_test_customer(self):
        for model in (decision_tree, random_forest):
            with self.subTest(model=model.__name__), tempfile.TemporaryDirectory() as temp_dir:
                folder = Path(temp_dir)
                paths = {
                    "PREDICTION_OUTPUT_PATH": folder / "predictions.csv",
                    "ROC_OUTPUT_PATH": folder / "roc.png",
                    "CONFUSION_MATRIX_OUTPUT_PATH": folder / "confusion_matrix.png",
                }
                with patch.multiple(model, **paths):
                    model.main()

                predictions = pd.read_csv(paths["PREDICTION_OUTPUT_PATH"])
                self.assertEqual(len(predictions), len(TEST_DATA))
                self.assertEqual(predictions.columns.tolist(), ["Prediction (churn)"])
                self.assertTrue(predictions["Prediction (churn)"].isin([0, 1]).all())
                self.assertGreater(paths["ROC_OUTPUT_PATH"].stat().st_size, 0)
                self.assertGreater(paths["CONFUSION_MATRIX_OUTPUT_PATH"].stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
