# 🚢 Titanic Survival Prediction using Logistic Regression

## 📌 Problem Statement
The goal of this project is to predict whether a passenger survived the Titanic disaster based on personal and travel-related features.

This is a **binary classification** problem:
- 0 → Did not survive
- 1 → Survived

---

## 📊 Dataset
Dataset used: **Titanic dataset (Kaggle)**

Features include:
- Sex
- Age
- Pclass
- SibSp
- Parch
- Fare
- Embarked

Target:
- Survived

---

## 🧪 Machine Learning Workflow

1. Data loading
2. Exploratory data analysis
3. Handling missing values
4. Encoding categorical features
5. Train / validation split
6. Model training (Logistic Regression)
7. Model evaluation
8. Prediction on test data
9. Kaggle submission file creation

---

## 🧠 Model Used
**Logistic Regression**

Reason:
- Suitable for binary classification
- Interpretable
- Efficient baseline model

---

## 📈 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Special focus was given to **Recall**, as false negatives are critical in survival prediction problems.

---

## ✅ Results
- The model achieved good accuracy on validation data
- Gender and passenger class were strong predictors
- Logistic Regression performed well with proper preprocessing

---

## 🛠️ Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

---

## 📦 Output
- `submission.csv` file ready for Kaggle submission

---

## 🔑 Key Takeaways
- Proper preprocessing is crucial
- Accuracy alone is not enough
- Logistic Regression is powerful for linearly separable data
