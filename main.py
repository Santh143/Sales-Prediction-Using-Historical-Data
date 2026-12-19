from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


project_folder = Path(__file__).parent
data_file = project_folder / "sales_data.csv"

# Load and inspect the historical sales records.
sales_data = pd.read_csv(data_file)

print("First five rows:")
print(sales_data.head())
print(f"\nRows and columns before cleaning: {sales_data.shape}")

print("\nMissing values before cleaning:")
print(sales_data.isnull().sum())

duplicate_count = sales_data.duplicated().sum()
print(f"\nDuplicate rows before cleaning: {duplicate_count}")

# Remove duplicates and convert Date values to datetime.
sales_data = sales_data.drop_duplicates()
sales_data["Date"] = pd.to_datetime(sales_data["Date"], errors="coerce")

invalid_date_count = sales_data["Date"].isnull().sum()
sales_data = sales_data.dropna(subset=["Date"])
print(f"Rows removed because Date was missing or invalid: {invalid_date_count}")

sales_data["Product"] = sales_data["Product"].fillna("Unknown")

numeric_columns = ["Quantity Sold", "Unit Price", "Total Sales"]
for column in numeric_columns:
    sales_data[column] = pd.to_numeric(sales_data[column], errors="coerce")
    sales_data[column] = sales_data[column].fillna(sales_data[column].median())

print(f"\nRows and columns after cleaning: {sales_data.shape}")
print("\nMissing values after cleaning:")
print(sales_data.isnull().sum())
print("\nDate column type after conversion:")
print(sales_data["Date"].dtype)

# Summarize the cleaned data and combine each month's product sales.
print("\nDataset information:")
sales_data.info()
print("\nSummary statistics:")
print(sales_data.describe())

sales_data["Year"] = sales_data["Date"].dt.year
sales_data["Month"] = sales_data["Date"].dt.month

monthly_sales = (
    sales_data.groupby(sales_data["Date"].dt.to_period("M"))["Total Sales"]
    .sum()
    .reset_index()
)
monthly_sales["Date"] = monthly_sales["Date"].dt.to_timestamp()
monthly_sales["Year"] = monthly_sales["Date"].dt.year
monthly_sales["Month"] = monthly_sales["Date"].dt.month

print("\nMonthly sales summary:")
print(monthly_sales[["Date", "Total Sales"]].to_string(index=False))

monthly_pattern = monthly_sales.groupby("Month")["Total Sales"].mean()
yearly_sales = monthly_sales.groupby("Year")["Total Sales"].sum()

# Draw historical trend, average sales by month, and total sales by year.
fig, axes = plt.subplots(3, 1, figsize=(10, 14))

axes[0].plot(monthly_sales["Date"], monthly_sales["Total Sales"], marker="o")
axes[0].set_title("Historical Monthly Sales")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Total Sales")
axes[0].grid(True)

axes[1].bar(monthly_pattern.index, monthly_pattern.values)
axes[1].set_title("Average Sales by Month")
axes[1].set_xlabel("Month Number")
axes[1].set_ylabel("Average Total Sales")
axes[1].set_xticks(range(1, 13))

axes[2].bar(yearly_sales.index.astype(str), yearly_sales.values)
axes[2].set_title("Yearly Sales")
axes[2].set_xlabel("Year")
axes[2].set_ylabel("Total Sales")

fig.tight_layout()
plt.show()

# Use calendar year and cyclical month features to represent trend and seasonality.
def add_date_features(data):
    features = pd.DataFrame(index=data.index)
    features["Year"] = data["Date"].dt.year
    features["Month Sin"] = np.sin(2 * np.pi * data["Date"].dt.month / 12)
    features["Month Cos"] = np.cos(2 * np.pi * data["Date"].dt.month / 12)
    return features


features = add_date_features(monthly_sales)
target = monthly_sales["Total Sales"]

# Keep the latest months for testing so evaluation follows the timeline.
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)

test_predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, test_predictions)
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_predictions)

print("\nModel evaluation on the latest 20% of historical months:")
print(f"MAE:  {mae:,.2f} (average absolute prediction error)")
print(f"MSE:  {mse:,.2f} (average squared prediction error)")
print(f"RMSE: {rmse:,.2f} (error in sales units)")
print(f"R-squared: {r2:.3f} (closer to 1 is generally better)")

# Compare predicted sales with actual sales in the test period.
test_dates = monthly_sales.loc[X_test.index, "Date"]
plt.figure(figsize=(10, 5))
plt.plot(test_dates, y_test, marker="o", label="Actual Sales")
plt.plot(test_dates, test_predictions, marker="o", label="Predicted Sales")
plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Predict each month in the year after the historical data ends.
future_dates = pd.date_range(
    start=monthly_sales["Date"].max() + pd.offsets.MonthBegin(1),
    periods=12,
    freq="MS",
)
future_data = pd.DataFrame({"Date": future_dates})
future_features = add_date_features(future_data)
future_data["Predicted Sales"] = model.predict(future_features)
future_data["Predicted Sales"] = future_data["Predicted Sales"].clip(lower=0)

predictions_file = project_folder / "predicted_sales.csv"
future_data[["Date", "Predicted Sales"]].to_csv(predictions_file, index=False)
print(f"\nFuture monthly predictions saved to: {predictions_file}")
print(future_data[["Date", "Predicted Sales"]].to_string(index=False))

plt.figure(figsize=(10, 5))
plt.plot(
    monthly_sales["Date"],
    monthly_sales["Total Sales"],
    marker="o",
    label="Historical Sales",
)
plt.plot(
    future_data["Date"],
    future_data["Predicted Sales"],
    marker="o",
    linestyle="--",
    label="Predicted Sales",
)
plt.title("Historical and Future Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
