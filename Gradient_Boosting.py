import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset
X = np.array([
    [1, 30], [2, 35], [3, 40],
    [4, 45], [5, 50], [6, 65],
    [7, 70], [8, 80], [9, 85],
    [10, 95]
])

y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Gradient Boosting
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Actual:", y_test)
print("Predicted:", predictions)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

# New prediction
new_student = [[7, 75]]

result = model.predict(new_student)

print("Prediction:", "Pass" if result[0] == 1 else "Fail")

# Feature importance
plt.bar(
    ['Study Hours', 'Previous Marks'],
    model.feature_importances_
)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Gradient Boosting Feature Importance")

plt.show()