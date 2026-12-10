
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Create custom dataset
data = {
    'Study_Hours': [1, 2, 2, 3, 3, 4, 5, 5, 6, 7, 8, 9],
    'Attendance': [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Result': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# Step 2: Separate input and output
X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Step 4: Create Logistic Regression model
model = LogisticRegression()

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Predict test results
y_pred = model.predict(X_test)

print("\nPredicted Results:", y_pred)
print("Actual Results:", y_test.values)

# Step 7: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Step 8: Predict for a new student
new_student = pd.DataFrame({
    'Study_Hours': [5],
    'Attendance': [75]
})

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("\nPrediction: Student will PASS")
else:
    print("\nPrediction: Student will FAIL")

print("Pass Probability:", model.predict_proba(new_student)[0][1])