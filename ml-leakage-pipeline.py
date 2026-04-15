import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- Task 1: Create Synthetic Dataset & Build Model ---
np.random.seed(42)  # For reproducibility

# Generating 100 records
n_records = 100
area_sqft = np.random.randint(500, 3500, n_records)
num_bedrooms = np.random.randint(1, 6, n_records)
age_years = np.random.randint(0, 50, n_records)

# Creating a realistic target: Price = 0.5*Area + 15*Bedrooms - 2*Age + Noise
price_lakhs = (0.5 * area_sqft) + (15 * num_bedrooms) - (2 * age_years) + np.random.normal(0, 50, n_records)

df = pd.DataFrame({
    'area_sqft': area_sqft,
    'num_bedrooms': num_bedrooms,
    'age_years': age_years,
    'price_lakhs': price_lakhs
})


X = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


print("--- Task 1 Results ---")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Coefficients: {dict(zip(X.columns, model.coef_.round(2)))}")


y_pred = model.predict(X_test)
comparison_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}).head(5)
print("\nFirst 5 Actual vs. Predicted values:")
print(comparison_df)


# --- Task 2: Evaluation Metrics ---
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Task 2 Results ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")

"""
Task 2 Explanation:
MAE tells us the average absolute error in price (Lakhs). 
RMSE shows the standard deviation of residuals, penalizing large errors more than MAE.
R2 indicates that our model explains approximately {r2*100:.1f}% of the variance in house prices.
"""


# --- Task 3: Residual Analysis ---
residuals = y_test - y_pred

plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=15, color='skyblue', edgecolor='black')
plt.title('Histogram of Residuals')
plt.xlabel('Residual (Actual - Predicted)')
plt.ylabel('Frequency')
plt.axvline(0, color='red', linestyle='--')
plt.show()

"""
Task 3 Explanation:
A residual is the difference between the actual observed value and the value predicted by the model.
The histogram's bell shape (centered around zero) suggests the errors are normally distributed,
meaning the model is unbiased and has captured the underlying patterns well.
"""