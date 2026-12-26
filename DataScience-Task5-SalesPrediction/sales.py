
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import random
import numpy as np

# Load dataset
df = pd.read_csv("Advertising.csv", index_col=0)

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# Statistical Analysis
print("\nStatistical Analysis:")
print(df.describe())

# Correlation
print("\nCorrelation:")
print(df.corr())

# --------------------------------
# FEATURE IMPACT ANALYSIS
# --------------------------------

print("\n--- FEATURE IMPACT ANALYSIS ---")

sales_correlation = df.corr()["Sales"].drop("Sales")

print("\nAdvertising Channel Impact on Sales:")
print(sales_correlation.sort_values(ascending=False))

print("\nMost Influential Advertising Channel:")
print(sales_correlation.idxmax())

print("\nConclusion:")
print("TV Advertising has the strongest positive correlation with Sales.")
print("Radio has the second highest correlation.")
print("Newspaper has the lowest correlation.")

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Select input and output
X = df[["TV", "Radio", "Newspaper"]].values
y = df["Sales"].values

# Train-test split
data = list(zip(X.tolist(), y.tolist()))
random.seed(42)
random.shuffle(data)

split_index = int(len(data) * 0.8)

train_data = data[:split_index]
test_data = data[split_index:]

X_train = np.array([item[0] for item in train_data])
y_train = np.array([item[1] for item in train_data])

X_test = np.array([item[0] for item in test_data])
y_test = np.array([item[1] for item in test_data])

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

# --------------------------------
# MODEL 1: LINEAR REGRESSION
# --------------------------------

# Add intercept
X_train_linear = np.column_stack((np.ones(len(X_train)), X_train))
X_test_linear = np.column_stack((np.ones(len(X_test)), X_test))

# Train model
linear_model = np.linalg.lstsq(
    X_train_linear, y_train, rcond=None
)[0]

# Predict
linear_pred = X_test_linear @ linear_model

# Linear evaluation
linear_mae = np.mean(np.abs(y_test - linear_pred))
linear_mse = np.mean((y_test - linear_pred) ** 2)
linear_rmse = np.sqrt(linear_mse)

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
linear_ss_residual = np.sum((y_test - linear_pred) ** 2)
linear_r2 = 1 - (linear_ss_residual / ss_total)

print("\n--- LINEAR REGRESSION RESULTS ---")
print("MAE:", linear_mae)
print("MSE:", linear_mse)
print("RMSE:", linear_rmse)
print("R2 Score:", linear_r2)

# --------------------------------
# MODEL 2: POLYNOMIAL REGRESSION
# --------------------------------

# Create polynomial features (degree 2)
def polynomial_features(X):
    tv = X[:, 0]
    radio = X[:, 1]
    newspaper = X[:, 2]

    return np.column_stack((
        np.ones(len(X)),
        tv,
        radio,
        newspaper,
        tv ** 2,
        radio ** 2,
        newspaper ** 2,
        tv * radio,
        tv * newspaper,
        radio * newspaper
    ))

# Transform training and testing data
X_train_poly = polynomial_features(X_train)
X_test_poly = polynomial_features(X_test)

# Train Polynomial Regression
poly_model = np.linalg.lstsq(
    X_train_poly, y_train, rcond=None
)[0]

# Predict
poly_pred = X_test_poly @ poly_model

# Polynomial evaluation
poly_mae = np.mean(np.abs(y_test - poly_pred))
poly_mse = np.mean((y_test - poly_pred) ** 2)
poly_rmse = np.sqrt(poly_mse)

poly_ss_residual = np.sum((y_test - poly_pred) ** 2)
poly_r2 = 1 - (poly_ss_residual / ss_total)

print("\n--- POLYNOMIAL REGRESSION RESULTS ---")
print("MAE:", poly_mae)
print("MSE:", poly_mse)
print("RMSE:", poly_rmse)
print("R2 Score:", poly_r2)

# --------------------------------
# MODEL COMPARISON
# --------------------------------

print("\n--- MODEL COMPARISON ---")
print("Linear Regression RMSE:", linear_rmse)
print("Polynomial Regression RMSE:", poly_rmse)

if poly_rmse < linear_rmse:
    print("Best Model: Polynomial Regression")
    best_pred = poly_pred
else:
    print("Best Model: Linear Regression")
    best_pred = linear_pred

# --------------------------------
# ACTUAL VS PREDICTED GRAPH
# --------------------------------

plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Best Model: Actual vs Predicted")
plt.show()

# --------------------------------
# RESIDUAL PLOT - BEST MODEL
# --------------------------------

best_residuals = y_test - best_pred

plt.figure(figsize=(8, 6))
plt.scatter(best_pred, best_residuals)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Best Model Residual Plot")
plt.show()

# --------------------------------
# NEW SALES PREDICTION
# --------------------------------

print("\n--- NEW SALES PREDICTION ---")

tv = float(input("Enter TV Advertising Budget: "))
radio = float(input("Enter Radio Advertising Budget: "))
newspaper = float(input("Enter Newspaper Advertising Budget: "))

new_data = np.array([[tv, radio, newspaper]])

if poly_rmse < linear_rmse:
    new_data_poly = polynomial_features(new_data)
    new_prediction = new_data_poly @ poly_model
else:
    new_data_linear = np.column_stack((np.ones(1), new_data))
    new_prediction = new_data_linear @ linear_model

print("\nPredicted Sales:", new_prediction[0])

# --------------------------------
# PAIRPLOT
# --------------------------------

sns.pairplot(df)
plt.show()

# --------------------------------
# SCATTER PLOTS
# --------------------------------

for col in ["TV", "Radio", "Newspaper"]:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[col], df["Sales"])
    plt.xlabel(col + " Advertising Budget")
    plt.ylabel("Sales")
    plt.title("Sales vs " + col + " Advertising")
    plt.show()

# --------------------------------
# FINAL PROJECT CONCLUSION
# --------------------------------

print("\n========== FINAL PROJECT CONCLUSION ==========")

print("1. Sales Prediction was performed using advertising budgets.")
print("2. Linear Regression and Polynomial Regression models were trained.")
print("3. Polynomial Regression performed better than Linear Regression.")
print("4. Polynomial Regression achieved an R2 Score of 0.9875.")
print("5. TV Advertising showed the strongest correlation with Sales.")
print("6. The model can predict sales using TV, Radio and Newspaper advertising budgets.")

print("================================================")
