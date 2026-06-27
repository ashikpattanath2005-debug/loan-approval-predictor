
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("loan_data.csv")

# Remove spaces from column names
df.columns = df.columns.str.strip()

# Convert text columns to numbers
from sklearn.preprocessing import LabelEncoder

education_encoder = LabelEncoder()
self_emp_encoder = LabelEncoder()
loan_encoder = LabelEncoder()

df['education'] = education_encoder.fit_transform(df['education'])
df['self_employed'] = self_emp_encoder.fit_transform(df['self_employed'])
df['loan_status'] = loan_encoder.fit_transform(df['loan_status'])

print("Education mapping:")
for i, label in enumerate(education_encoder.classes_):
    print(label, "=", i)

print("\nSelf Employed mapping:")
for i, label in enumerate(self_emp_encoder.classes_):
    print(label, "=", i)

print("\nLoan Status mapping:")
for i, label in enumerate(loan_encoder.classes_):
    print(label, "=", i)

print(df['education'].unique())
print(df['self_employed'].unique())
print(df['loan_status'].unique())

# Remove loan_id
df = df.drop('loan_id', axis=1)

# Features and target
X = df.drop('loan_status', axis=1)
y = df['loan_status']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Random Forest Accuracy =", accuracy)
import joblib

joblib.dump(model, "loan_model.pkl")

print("Model saved successfully!")