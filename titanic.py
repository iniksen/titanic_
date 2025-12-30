# Titanic Survival Prediction using Logistic Regression
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# 1. Load Data
# -----------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# -----------------------------
# 2. Handle Missing Values
# -----------------------------
train["Age"].fillna(train["Age"].median(), inplace=True)
test["Age"].fillna(test["Age"].median(), inplace=True)

train["Embarked"].fillna(train["Embarked"].mode()[0], inplace=True)
test["Fare"].fillna(test["Fare"].median(), inplace=True)

# Drop Cabin (too many missing values)
train.drop("Cabin", axis=1, inplace=True)
test.drop("Cabin", axis=1, inplace=True)

# -----------------------------
# 3. Encode Categorical Features
# -----------------------------
train["Sex"] = train["Sex"].map({"male": 0, "female": 1})
test["Sex"] = test["Sex"].map({"male": 0, "female": 1})

train = pd.get_dummies(train, columns=["Embarked"], drop_first=True)
test = pd.get_dummies(test, columns=["Embarked"], drop_first=True)

# -----------------------------
# 4. Feature / Target Split
# -----------------------------
X = train.drop("Survived", axis=1)
y = train["Survived"]

X.drop(["PassengerId", "Name", "Ticket"], axis=1, inplace=True)
test_ids = test["PassengerId"]
test.drop(["PassengerId", "Name", "Ticket"], axis=1, inplace=True)

# -----------------------------
# 5. Train / Validation Split
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 6. Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# 7. Evaluation
# -----------------------------
y_pred = model.predict(X_val)

print("Accuracy:", accuracy_score(y_val, y_pred))
print(confusion_matrix(y_val, y_pred))
print(classification_report(y_val, y_pred))

# Confusion Matrix Visualization
sns.heatmap(confusion_matrix(y_val, y_pred), annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.show()

# -----------------------------
# 8. Predict on Test Data
# -----------------------------
test_predictions = model.predict(test)

# -----------------------------
# 9. Create Submission File
# -----------------------------
submission = pd.DataFrame({
    "PassengerId": test_ids,
    "Survived": test_predictions
})

submission.to_csv("submission.csv", index=False)
print("✅ submission.csv created successfully")
