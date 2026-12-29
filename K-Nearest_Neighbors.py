import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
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

# Create KNN
model = KNeighborsClassifier(n_neighbors=3)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Actual:", y_test)
print("Predicted:", predictions)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

# New student
new_student = [[7, 75]]

result = model.predict(new_student)

print("Prediction:", "Pass" if result[0] == 1 else "Fail")

# Graph
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm')

plt.scatter(
    new_student[0][0],
    new_student[0][1],
    color='green',
    marker='*',
    s=200,
    label='New Student'
)

plt.xlabel("Study Hours")
plt.ylabel("Previous Marks")
plt.title("K-Nearest Neighbors")
plt.legend()
plt.show()