import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [40, 45, 50, 55, 60, 70, 75, 80, 90, 95],
    'Previous_Marks': [30, 35, 40, 45, 50, 60, 65, 75, 85, 90],
    'Result': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[['Study_Hours', 'Attendance', 'Previous_Marks']]
y = df['Result']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Actual:", y_test.values)
print("Predicted:", predictions)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

# New student
new_student = pd.DataFrame(
    [[7, 80, 75]],
    columns=['Study_Hours', 'Attendance', 'Previous_Marks']
)

result = model.predict(new_student)

print("Prediction:", "Pass" if result[0] == 1 else "Fail")

# Feature importance
plt.bar(X.columns, model.feature_importances_)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Random Forest Feature Importance")

plt.show()