import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import threading
import time
import webbrowser
import socket

# --------------------------------
# Auto-open browser if not opened
# --------------------------------
PORT = 8501

def is_port_open(port):
    """Check if a port is open (meaning Streamlit server is running)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("localhost", port)) == 0

def auto_open_browser():
    """Wait until Streamlit is running, then open browser."""
    for _ in range(20):  # wait max ~10 seconds
        if is_port_open(PORT):
            #webbrowser.open(f"http://localhost:{PORT}")
            print(f"✅ Opening browser at http://localhost:{PORT}")
            return
        time.sleep(0.5)
    print("⚠ Could not open browser automatically.")

# Run in background thread
threading.Thread(target=auto_open_browser, daemon=True).start()

# --------------------------------
# Streamlit Config
# --------------------------------
st.set_page_config(page_title="🚗 Used Car Price Predictor", layout="centered")


# -----------------------------
# Load model safely
# -----------------------------
@st.cache_resource
def load_model():
    if os.path.exists("model.joblib"):
        return joblib.load("model.joblib")
    else:
        st.warning("⚠ model.joblib not found. Predictions will be random (demo mode).")
        return None

model = load_model()

# -----------------------------
# Load sample dataset
# -----------------------------
if os.path.exists("D:\PW Data Science\Project\Car Prediction App\cars.csv"):
    sample = pd.read_csv("D:\PW Data Science\Project\Car Prediction App\cars.csv")
else:
    st.warning("⚠ cars.csv not found. Using demo data.")
    sample = pd.DataFrame({
        'brand': ['Maruti', 'Hyundai', 'Honda', 'Toyota'],
        'fuel_type': ['Petrol', 'Diesel', 'CNG', 'Hybrid'],
        'transmission': ['Manual', 'Automatic', 'Manual', 'Automatic'],
        'price': [300000, 500000, 400000, 600000]
    })

# -----------------------------
# Page title
# -----------------------------
st.title("🚗 Used Car Price Predictor")
st.write("Fill in the details to estimate the selling price of your car.")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Car Details")
brand = st.sidebar.selectbox("Brand", sorted(sample['brand'].unique()))
year = st.sidebar.slider("Year of Manufacture", 1990, 2024, 2015)
mileage = st.sidebar.number_input("Mileage (km)", min_value=0, max_value=1000000, value=50000, step=1000)
engine_size = st.sidebar.selectbox("Engine size (L)", [0.8,1.0,1.2,1.4,1.6,2.0,2.5,3.0,4.0,5.0], index=3)
fuel_type = st.sidebar.selectbox("Fuel Type", sorted(sample['fuel_type'].unique()))
transmission = st.sidebar.radio("Transmission", sorted(sample['transmission'].unique()))

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("Predict Price"):
    car_age = 2024 - year
    X = pd.DataFrame([{
        'brand': brand,
        'transmission': transmission,
        'fuel_type': fuel_type,
        'car_age': car_age,
        'mileage': mileage,
        'engine_size': engine_size
    }])

    if model:
        price_pred = model.predict(X)[0]
    else:
        price_pred = np.random.randint(300000, 800000)  # demo mode

    st.markdown(f"### 💰 Estimated Selling Price: ₹ {price_pred:,.0f}")

# -----------------------------
# EDA Section
# -----------------------------
st.subheader("📊 Data Snapshot")
st.dataframe(sample.head())

st.subheader("📈 Price Distribution")
fig, ax = plt.subplots()
ax.hist(sample['price'], bins=20, color='skyblue', edgecolor='black')
ax.set_xlabel("Price")
ax.set_ylabel("Count")
st.pyplot(fig)

st.subheader("🏆 Average Price by Brand (Top 10)")
avg_by_brand = sample.groupby('brand')['price'].mean().sort_values(ascending=False).head(10)
st.bar_chart(avg_by_brand)



#output in terminal:- streamlit run "D:/PW Data Science/Project/Car Prediction App/streamlit_car_prediction_app.py"
