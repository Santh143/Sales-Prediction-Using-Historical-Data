# Sales Prediction Using Historical Data

A beginner-friendly Python project that will use historical sales data and
Linear Regression to predict future monthly sales.

## Project files

- `main.py` — cleans the data, explores sales patterns, trains and evaluates a model, and plots predictions.
- `sales_data.csv` — sample sales records from January 2023 through December 2024.
- `requirements.txt` — Python packages used by the project.
- `predicted_sales.csv` — generated with the next 12 monthly sales predictions.

## Setup in VS Code

1. Open this folder in VS Code.
2. Select a Python interpreter.
3. Open the VS Code terminal and install the required packages:

   ```text
   pip install -r requirements.txt
   ```

## Run the project

Run `main.py` from VS Code or the terminal. The script prints data summaries
and model evaluation metrics, displays the sales charts, and saves the future
monthly forecasts in `predicted_sales.csv`.

The model is a simple teaching example: it uses calendar year and cyclical
month features, then holds out the latest 20% of months for testing. MAE and
RMSE report typical error in sales units; MSE squares those errors, and R-squared
describes how well predictions match the test data (a value nearer 1 is
generally better).

This small sample produces a negative test R-squared, meaning this first model
does not yet outperform simply predicting the test-set average. Treat its
forecasts as a learning example, not a reliable business forecast.
