# train_model.py
import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------
# 1. Load Dataset
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE_DIR, "data", "Dataset.csv"))

print("First 5 rows:\n", df.head())
print("Dataset shape:", df.shape)
print("Info:")
print(df.info())
print("Missing values:\n", df.isnull().sum())

# -------------------------------
# 2. Data Cleaning
# -------------------------------
# Handle missing values
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mean(), inplace=True)
df['Credit_History'].fillna(df['Credit_History'].mean(), inplace=True)
for col in ['Gender','Married','Dependents']:
    df[col].fillna(df[col].mode()[0], inplace=True)

# -------------------------------
# 3. Exploratory Data Analysis (optional plots)
# -------------------------------
# Countplots (example: Gender, Married, Education)
for col in ['Gender','Married','Education']:
    sns.countplot(x=col, data=df)
    plt.title(f"Countplot of {col}")
    plt.show()

# Correlation heatmap (only numeric columns)
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# 4. Feature Engineering
# -------------------------------
df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
df['ApplicantIncomeLog'] = np.log1p(df['ApplicantIncome'])
df['LoanAmount_log'] = np.log1p(df['LoanAmount'])

# Drop unnecessary columns
drop_cols = ['Loan_ID','ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Total_Income']
df.drop(columns=drop_cols, inplace=True, errors='ignore')

# -------------------------------
# 5. Encoding categorical variables
# -------------------------------
encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# -------------------------------
# 6. Train/Test Split
# -------------------------------
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]  # already encoded by LabelEncoder above

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# -------------------------------
# 7. Model Building
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n=== {name} ===")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 8. Select best model
# -------------------------------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print("\nBest model selected:", best_model_name, "with accuracy:", results[best_model_name])

# -------------------------------
# 9. Save Artifacts
# -------------------------------
out_dir = Path("model")
out_dir.mkdir(exist_ok=True)

joblib.dump(best_model, out_dir / "loan_model.joblib")
joblib.dump(encoders, out_dir / "encoders.joblib")
joblib.dump(list(X.columns), out_dir / "feature_columns.joblib")

print("✅ Saved: loan_model.joblib, encoders.joblib, feature_columns.joblib")
