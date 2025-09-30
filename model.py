import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
data = pd.read_csv("D:\PW Data Science\Project\Car Prediction App\cars.csv")

# Features & Target
X = data[['brand', 'model', 'year', 'mileage', 'engine_size', 'fuel_type', 'transmission']]
y = data['price']

# Categorical & numerical columns
categorical_features = ['brand', 'model', 'fuel_type', 'transmission']
numerical_features = ['year', 'mileage', 'engine_size']

# Preprocessing (OneHotEncode categorical, passthrough numerical)
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', 'passthrough', numerical_features)
    ]
)

# ML Pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, "car_price_model.pkl")

print("✅ Model trained and saved as car_price_model.pkl")
