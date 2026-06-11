import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/train.csv")

print("Dataset loaded successfully")
print("Shape:", df.shape)

# Drop Loan_ID if present
if "Loan_ID" in df.columns:
    df.drop("Loan_ID", axis=1, inplace=True)

# Define categorical and numerical columns
categorical_cols = [
    'Gender',
    'Married',
    'Dependents',
    'Education',
    'Self_Employed',
    'Property_Area',
    'Loan_Status'
]

numerical_cols = [
    'ApplicantIncome',
    'CoapplicantIncome',
    'LoanAmount',
    'Loan_Amount_Term',
    'Credit_History'
]

# Fill missing values
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

for col in numerical_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

# Encode categorical variables
encoders = {}

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

# Features and target
target = "Loan_Status"

X = df.drop(columns=[target])
y = df[target]

print("Training/Test Split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training XGBoost Model...")

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    n_jobs=1,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# Predictions
preds = model.predict(X_test)

accuracy = accuracy_score(y_test, preds)

print("\nModel Performance")
print("------------------")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, preds))

# Save model
joblib.dump(model, "models/loan_model.pkl")
joblib.dump(encoders, "models/encoders.pkl")

print("\nModel saved successfully!")
print("Saved to: models/loan_model.pkl")