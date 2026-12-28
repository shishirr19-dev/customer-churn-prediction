# Customer Churn Prediction

This project uses customer data to predict who might leave a service. It tries two models: a decision tree and a random forest.

`Customer_Churn_Train.csv` includes the known answers. `Customer_Churn_Test_no_labels.csv` does not, so the models make predictions for those customers.

## Run the project

Use Python 3.13. Open a terminal in this folder and run:

```powershell
python -m pip install -r requirements.txt
python feature_engineering.py
python DecisionTree_CPD.py
python RandomForest_CPD.py
```

The first script prepares the data. The other two create prediction CSV files and charts. The charts show how each model performed on some of the training data. The new files are saved in this folder.

## Run the tests

```powershell
python -m unittest discover -s tests -v
```

The tests check that data is prepared correctly and that the scripts create the expected files.

## GitHub Actions

GitHub runs the tests when you push changes or open a pull request. After a push passes the tests, it also runs the scripts. To download the results, open the run in the **Actions** tab and look for the `customer-churn-results` file. You can also start the workflow manually from the Actions tab.
