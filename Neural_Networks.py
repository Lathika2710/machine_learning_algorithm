import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Dataset
X = np.array([
    [1, 30], [2, 35], [3, 40],
    [4, 45], [5, 50], [6, 65],
    [7, 70], [8, 80], [9, 85],
    [10, 95],
    [2, 30], [3, 45], [5, 55],
    [7, 75], [8, 85], [9, 90]
])

y = np.array([
    0, 0, 0, 0, 0, 1, 1, 1,
    1, 1, 0, 0, 0, 1, 1, 1
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create Neural Network
model = MLPClassifier(
    hidden_layer_sizes=(8, 4),
    activation='relu',
    max_iter=2000,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Actual:", y_test)
print("Predicted:", predictions)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

# New student
new_student = np.array([[7, 75]])

new_student = scaler.transform(new_student)

result = model.predict(new_student)

probability = model.predict_proba(new_student)

print("Prediction:", "Pass" if result[0] == 1 else "Fail")

print("Pass Probability:", probability[0][1])

# Training loss graph
plt.plot(model.loss_curve_)

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Neural Network Training Loss")

plt.show()