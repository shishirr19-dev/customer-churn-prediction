# Customer churn prediction

This project explores customer churn and trains a decision tree and a random forest. The training CSV contains known churn outcomes. The test CSV has no churn labels, so its predictions cannot be scored.

## Run the scripts

Use Python 3.13 and install the dependencies:

```powershell
python -m pip install -r requirements.txt
python feature_engineering.py
python DecisionTree_CPD.py
python RandomForest_CPD.py
```

Each script reads the two `Customer_Churn_*.csv` files in this folder. It writes its results beside the scripts. The feature script writes two processed CSVs and a correlation CSV. Each model writes a prediction CSV and two PNG charts. Those generated files are ignored by Git.

The model charts use a held-out 30% of the labeled training data. The prediction CSVs contain results for the unlabeled test data.

## Run the tests

```powershell
python -m unittest discover -s tests -v
```

GitHub Actions runs the same tests for pushes and pull requests. On a push or a manual run, it also runs all three scripts and uploads their CSVs and charts as a downloadable `customer-churn-results` artifact. This is the delivery step; there is no app or server to deploy.
