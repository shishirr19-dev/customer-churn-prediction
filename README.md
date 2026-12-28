# Customer churn prediction

This project prepares customer data and predicts churn with a decision tree and a random forest. `Customer_Churn_Train.csv` has known churn outcomes. `Customer_Churn_Test_no_labels.csv` has no outcomes, so we can generate predictions for it but cannot measure their accuracy.

## Run the scripts

From this folder, use Python 3.13 and run:

```powershell
python -m pip install -r requirements.txt
python feature_engineering.py
python DecisionTree_CPD.py
python RandomForest_CPD.py
```

The feature script writes two processed CSVs and a correlation CSV. Each model writes a prediction CSV, an ROC chart, and a confusion matrix chart. These files appear in this folder and are ignored by Git.

The charts measure performance on a held-out 30% of the labeled training data. The prediction CSVs contain one prediction per customer in the unlabeled test data.

## Run the tests

The tests check data preparation, class balancing, prediction files, and generated charts. Run them with:

```powershell
python -m unittest discover -s tests -v
```

## GitHub Actions

The workflow runs the tests on every push and pull request. After a successful push, or when you start it manually, it runs all three scripts and uploads their CSVs and charts as a `customer-churn-results` artifact. Open the workflow run in GitHub's **Actions** tab to download it. This project produces files rather than a deployed app.
