📖 Project Description

This project is a Machine Learning–powered web application that predicts the resale price of used cars based on key attributes like brand, year, mileage, fuel type, transmission, and engine size.
It allows users to input their car details in a Streamlit web app and instantly get an estimated selling price 💰.
The system also provides data visualizations such as price distribution and average price by brand for deeper insights 📊.

🧮 Algorithm
    The prediction model is built using the Random Forest Regressor 🌳, which is an ensemble learning algorithm that:
        Creates multiple decision trees from different subsets of the dataset.
        Aggregates predictions from all trees to give a robust and accurate price estimate.
        Handles both categorical (brand, fuel, transmission) and numerical (mileage, car age, engine size) data effectively.

👉 Preprocessing includes:
    🔢 Standard Scaling of numerical features.
    🏷️ One-Hot Encoding for categorical variables.
    Splitting data into Training (70%), Validation (20%), and Testing (10%) for performance evaluation.

✨ Key Features
    🔍 Interactive Streamlit App – User-friendly UI to input car details and get instant predictions.
    💡 Real-time Price Prediction – Estimates resale value based on trained ML model.
    📊 Data Visualization – Price distribution histogram and brand-wise average price charts.
    🛠️ ML Pipeline – Automated preprocessing and model training pipeline.
    📂 Model Persistence – Trained model saved with joblib for reuse.
    ⚡ Performance Metrics – MAE, RMSE, and R² score displayed for evaluation.

🛠️ Technologies Used
    Frontend & Dashboard: 🎨 Streamlit
    Data Handling: 🐼 Pandas, NumPy
    Visualization: 📈 Matplotlib, Streamlit Charts
    Machine Learning: 🤖 Scikit-learn (Random Forest, Pipeline, Preprocessing)
    Model Saving & Loading: 💾 Joblib
    Programming Language: 🐍 Python


🎯 Purpose
    The purpose of this project is to:
        ✅ Help individuals estimate the fair market price of their used cars before selling.
        ✅ Assist buyers in avoiding overpriced deals.
        ✅ Demonstrate real-world application of ML in the automobile resale market.
        ✅ Provide a hands-on learning experience in building, training, and deploying ML models with visualization.
