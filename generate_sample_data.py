# generate_sample_data.py
# Generates a small synthetic used-cars dataset (cars.csv).
import pandas as pd
import numpy as np
import random

np.random.seed(42)
n = 2000

years = np.random.randint(2000, 2024, size=n)
mileages = np.random.randint(5000, 300000, size=n)
engine_sizes = np.round(np.random.uniform(0.8, 5.0, size=n), 1)
fuel_types = np.random.choice(['Petrol','Diesel','CNG','Electric','Hybrid'], size=n, p=[0.6,0.25,0.08,0.03,0.04])
transmissions = np.random.choice(['Manual','Automatic'], size=n, p=[0.7,0.3])
brands = np.random.choice(['Maruti','Hyundai','Honda','Toyota','Mahindra','Tata','Kia','Ford','MG','Skoda'], size=n)
models = ['Model'+str(i) for i in np.random.randint(1,20,size=n)]

# base price roughly depends on year, brand and engine size
base_price = 200000 + (years - 2000) * 7000 + engine_sizes * 20000
brand_factor = {b: np.random.randint(-30000, 80000) for b in np.unique(brands)}
brand_adj = np.array([brand_factor[b] for b in brands])
mileage_factor = -0.05 * mileages  # higher mileage -> lower price
fuel_adj = np.where(fuel_types == 'Diesel', 20000, np.where(fuel_types=='Electric', 70000, 0))
trans_adj = np.where(transmissions == 'Automatic', 15000, 0)

price = base_price + brand_adj + mileage_factor + fuel_adj + trans_adj
# add noise and clip
price = np.maximum(20000, (price + np.random.normal(0, 30000, size=n)).astype(int))

df = pd.DataFrame({
    'brand': brands,
    'model': models,
    'year': years,
    'mileage': mileages,
    'engine_size': engine_sizes,
    'fuel_type': fuel_types,
    'transmission': transmissions,
    'price': price
})

df.to_csv('cars.csv', index=False)
print("Saved cars.csv with", len(df), "rows.")
