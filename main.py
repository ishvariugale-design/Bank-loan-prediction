# LOAN PREDICTION USING LOGISTIC REGRESSION

# 1. Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 2. Load dataset
df = pd.read_csv("loan.csv")

print(df.head())
print(df.columns)

# 3. Remove Loan_ID column
df = df.drop("Loan_ID", axis=1)

# 4. Check missing values
print(df.isnull().sum())

# 5. Separate numerical columns
num_col = df.select_dtypes(include="number").columns
print(num_col)


# Fill missing values

for i in df.columns:
    if df[i].dtype == "str" or df[i].dtype == "object":
        df[i] = df[i].fillna(df[i].mode()[0])
    else:
        df[i] = df[i].fillna(df[i].mean())

print(df.isnull().sum())



# LABEL ENCODING

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for i in df.columns:
    if df[i].dtype == "str" or df[i].dtype == "object":
        df[i] = le.fit_transform(df[i])

print("After Label Encoding:")
print(df.head())
print(df.dtypes)


from sklearn.model_selection import train_test_split

# Separate input and output
x = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42
)

# Check shape
print("X Train:", x_train.shape)
print("X Test:", x_test.shape)
print("Y Train:", y_train.shape)
print("Y Test:", y_test.shape)
#fit the model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)
print("Model Training Successful!")
# save the trained model as pickel 
import joblib
# Save trained model
joblib.dump(model, "Logistic_model.pkl")

print("Model Saved Successfully!")