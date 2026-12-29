import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [35, 40, 50, 55, 65, 70, 75, 85, 90, 95]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Study_Hours']]
y = df['Marks']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Prediction
predictions = model.predict(X)

# Predict marks for 7.5 hours
new_prediction = model.predict([[7.5]])

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Predicted marks for 7.5 hours:", new_prediction[0])

print("MSE:", mean_squared_error(y, predictions))
print("R2 Score:", r2_score(y, predictions))

# Graph
plt.scatter(X, y, label="Actual Marks")
plt.plot(X, predictions, color="red", label="Best Fit Line")

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Linear Regression")
plt.legend()
plt.show()