import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("sales_data.csv")

X = data[['Month']]
y = data['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future months
future_months = pd.DataFrame({'Month': [13, 14, 15, 16]})
predictions = model.predict(future_months)

print("Future Sales Predictions:")
for month, sale in zip(future_months['Month'], predictions):
    print(f"Month {month}: {sale:.2f}")

# Plot
plt.scatter(X, y, label="Actual Sales")
plt.plot(data['Month'], model.predict(X), label="Trend Line")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Forecasting")
plt.legend()
plt.show()