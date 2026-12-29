import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)

result = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    hours, result, test_size=0.2, random_state=42
)

# Create model
model = LogisticRegression()

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Actual:", y_test)
print("Predicted:", predictions)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

# New prediction
new_student = [[6.5]]

prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

print("Student Result:", "Pass" if prediction[0] == 1 else "Fail")
print("Pass Probability:", probability[0][1])

# Graph
plt.scatter(hours, result, label="Actual Results")

plt.plot(
    hours,
    model.predict_proba(hours)[:, 1],
    color="red",
    label="Probability Curve"
)

plt.xlabel("Study Hours")
plt.ylabel("Pass Probability")
plt.title("Logistic Regression")
plt.legend()
plt.show()