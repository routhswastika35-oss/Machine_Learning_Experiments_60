
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix

# Step 1: Create custom dataset
data = {
    'Study_Hours': [1, 2, 2, 3, 3, 4, 5, 5, 6, 7, 8, 9],
    'Attendance': [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Result': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Step 2: Separate input and output
X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Step 4: Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Calculate predicted probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Step 6: Compare different thresholds
thresholds = [0.3, 0.5, 0.7]

results = []

for threshold in thresholds:

    # Apply decision threshold
    y_pred = (y_prob >= threshold).astype(int)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        'Threshold': threshold,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1
    })

    print("\nThreshold:", threshold)
    print("Predicted Results:", y_pred)
    print("Actual Results:", y_test.values)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# Step 7: Display comparison
comparison = pd.DataFrame(results)

print("\nThreshold Comparison:")
print(comparison.to_string(index=False))