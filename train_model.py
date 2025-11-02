import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib, os

# Load dataset
df = pd.read_csv("train.csv")

# Clean TotalCharges (sometimes blank)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()

# Remove non-predictive columns
df = df.drop(['customerID'], axis=1)

# Encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df.drop('Churn_Yes', axis=1)
y = df['Churn_Yes']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and column names
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/churn_model.pkl")
joblib.dump(list(X.columns), "model/feature_names.pkl")

print("✅ Model trained successfully!")
print(f"🎯 Accuracy: {model.score(X_test, y_test)*100:.2f}%")
print(f"✅ Model and features saved to 'model/' folder")
