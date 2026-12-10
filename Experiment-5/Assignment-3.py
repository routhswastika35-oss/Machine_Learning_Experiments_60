
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

# Step 1: Create custom student dataset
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
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Step 4: Create and train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Step 6: Calculate ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test, y_prob, pos_label=1
)

# Step 7: Calculate AUC score
auc_score = roc_auc_score(y_test, y_prob)

print("\nAUC Score:", round(auc_score, 4))

# Step 8: Display predicted probabilities
print("\nPredicted Pass Probabilities:")
print(y_prob)

# Step 9: Plot ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr, tpr,
    color='blue',
    linewidth=2,
    label=f'Logistic Regression (AUC = {auc_score:.4f})'
)

# Random classifier line
plt.plot(
    [0, 1], [0, 1],
    color='red',
    linestyle='--',
    label='Random Classifier'
)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Student Pass/Fail Prediction')

plt.legend(loc='lower right')
plt.grid(True)
plt.show()
