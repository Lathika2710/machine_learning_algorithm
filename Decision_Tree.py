import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [40, 45, 50, 55, 60, 70, 75, 80, 90, 95],
    'Result': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Input and Output
X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = DecisionTreeClassifier(max_depth=3)
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, predictions) * 100)

# New student prediction
result = model.predict(pd.DataFrame(
    [[7, 80]], columns=['Study_Hours', 'Attendance']
))

print("Student Result:", "Pass" if result[0] == 1 else "Fail")

# Visualize tree
plot_tree(model, feature_names=['Study Hours', 'Attendance'],
          class_names=['Fail', 'Pass'], filled=True)
plt.show()