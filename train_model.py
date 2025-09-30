# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import sklearn
import math

# 1) Load data
df = pd.read_csv('cars.csv')
print("Rows:", len(df))
print(df.head())

# Basic cleaning
df = df.drop_duplicates().dropna()

# Create additional feature
df['car_age'] = 2024 - df['year']

# Features & target
features = ['brand', 'transmission', 'fuel_type', 'car_age', 'mileage', 'engine_size']
target = 'price'

X = df[features]
y = df[target]

# Train/Val/Test split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.3333, random_state=42)

# Preprocessing
numeric_features = ['car_age', 'mileage', 'engine_size']
numeric_transformer = StandardScaler()

categorical_features = ['brand', 'transmission', 'fuel_type']

# Fix for OneHotEncoder param change in sklearn >=1.2
if int(sklearn.__version__.split(".")[1]) >= 2:
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
else:
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse=False)

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1))
])

# Train
print("Training model...")
model.fit(X_train, y_train)

# Predict on validation
y_val_pred = model.predict(X_val)
print("Validation MAE:", mean_absolute_error(y_val, y_val_pred))

# Handle RMSE calculation for old sklearn
try:
    val_rmse = mean_squared_error(y_val, y_val_pred, squared=False)  # New versions
except TypeError:
    val_rmse = math.sqrt(mean_squared_error(y_val, y_val_pred))  # Old versions
print("Validation RMSE:", val_rmse)

print("Validation R2:", r2_score(y_val, y_val_pred))

# Predict on test
y_test_pred = model.predict(X_test)
print("Test MAE:", mean_absolute_error(y_test, y_test_pred))

try:
    test_rmse = mean_squared_error(y_test, y_test_pred, squared=False)
except TypeError:
    test_rmse = math.sqrt(mean_squared_error(y_test, y_test_pred))
print("Test RMSE:", test_rmse)

print("Test R2:", r2_score(y_test, y_test_pred))

# Save model
joblib.dump(model, 'model.joblib')
print("✅ Model saved as model.joblib")
