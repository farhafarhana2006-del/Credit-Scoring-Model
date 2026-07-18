import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import joblib

# Load German Credit Data (direct URL)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
columns = ['checking_status', 'duration', 'credit_history', 'purpose', 'amount', 
           'savings', 'employment', 'installment_rate', 'personal_status', 
           'other_parties', 'residence_since', 'property_magnitude', 'age', 
           'other_payment_plans', 'housing', 'existing_credits', 'job', 
           'num_dependents', 'own_telephone', 'foreign_worker', 'credit_risk']

df = pd.read_csv(url, sep=' ', header=None, names=columns)

# Quick preprocessing
df['credit_risk'] = df['credit_risk'].map({1: 0, 2: 1})  # 0=Good, 1=Bad
X = df.drop('credit_risk', axis=1)
y = df['credit_risk']

# Encode categorical columns
for col in X.select_dtypes(include=['object']).columns:
    X[col] = LabelEncoder().fit_transform(X[col])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train) 
# Predict & Evaluate
y_pred = model.predict(X_test)
print("="*50)
print("TASK 1: CREDIT SCORING MODEL - RESULTS")
print("="*50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:,1]):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Good Credit', 'Bad Credit']))

# Save model
joblib.dump(model, 'credit_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\n✅ Model saved as 'credit_model.pkl'")
print("✅ TASK 1 COMPLETE!") 