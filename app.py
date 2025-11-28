import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import numpy as np
import os
import sys

from flask import Flask, request, jsonify
from flask_cors import CORS 

# --- Configuration ---
DATA_FILE = "data.csv"
TARGET_COLUMN = "price"
RANDOM_SEED = 42

# Features must match your training data columns
FEATURES_NUMERICAL = ["sqft_living", "bedrooms", "bathrooms", "floors", "waterfront", "view", "condition", "sqft_above", "sqft_basement", "yr_built"]
FEATURES_CATEGORICAL = ["city"] 
ALL_FEATURES = FEATURES_NUMERICAL + FEATURES_CATEGORICAL

# Global variables to hold the trained model and feature names
MODEL = None
TRAINED_FEATURE_NAMES = None

# --- Core Functions ---

def load_data():
    """Load and preprocess data."""
    if not os.path.exists(DATA_FILE):
        print(f"❌ Error: Data file not found at {DATA_FILE}.")
        # Exit instead of returning None to stop execution if data is missing
        # This will be caught during Render deployment if the file is missing
        sys.exit(1)
        
    try:
        df = pd.read_csv(DATA_FILE)
        
        # Simple Cleaning: Replace non-sensical zero bedrooms with the median
        if "bedrooms" in FEATURES_NUMERICAL:
            median_bedrooms = df["bedrooms"].median()
            df["bedrooms"] = df["bedrooms"].replace(0, median_bedrooms)
            
        print("✅ Data loaded and cleaned.")
        return df
    except Exception as e:
        print(f"❌ An error occurred while loading data: {e}")
        sys.exit(1)

def train_model(df):
    """Trains the Random Forest model and returns the model and feature names."""
    global MODEL, TRAINED_FEATURE_NAMES

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN]

    # One-Hot Encoding for Location (City)
    print("🔧 Applying One-Hot Encoding to 'city'...")
    X_processed = pd.get_dummies(X, columns=FEATURES_CATEGORICAL, drop_first=True)
    
    # Handle NaN/Inf values
    X_processed = X_processed.replace([np.inf, -np.inf], np.nan).fillna(X_processed.mean())
    
    # Train the Random Forest Model
    print("Model: Training a Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1, max_depth=10)
    
    # Use the entire processed dataset for training stability in deployment
    model.fit(X_processed, y)
    
    MODEL = model
    TRAINED_FEATURE_NAMES = X_processed.columns.tolist()
    print("✅ Model trained successfully and ready for deployment.")

# --- Model Training (Executed before Flask runs on Gunicorn) ---

# 1. Load Data
df_data = load_data()

# 2. Train Model
if df_data is not None:
    train_model(df_data)

# --- Flask API Setup ---

app = Flask(__name__)
# Enable CORS to allow your HTML frontend (from a different origin) to access the API
CORS(app) 

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint to receive house data and return predicted price."""
    
    if MODEL is None or TRAINED_FEATURE_NAMES is None:
        return jsonify({"error": "Model not trained. Server setup failed."}), 500

    try:
        # Get data from the POST request (sent as JSON from the frontend)
        data = request.get_json(force=True)
        
        # 1. Create a DataFrame from the single row of user input
        sample_house = pd.DataFrame([data])

        # 2. Apply the same One-Hot Encoding transformation
        sample_encoded = pd.get_dummies(sample_house, columns=FEATURES_CATEGORICAL, drop_first=True)

        # 3. Align features (CRITICAL STEP for deployment)
        
        # Create a blank row with all features the model expects, set to 0
        final_features = pd.DataFrame(0, index=[0], columns=TRAINED_FEATURE_NAMES)

        # Populate the known numerical features
        for feature in FEATURES_NUMERICAL:
            # Use .get with a default of 0 in case the frontend is missing a field
            final_features[feature] = data.get(feature, 0)

        # Populate the known City (one-hot encoded) feature
        city_input = data.get("city", "").strip()
        city_col_name = f"city_{city_input}"
        
        if city_col_name in final_features.columns:
            final_features[city_col_name] = 1
        
        # 4. Make the Prediction
        prediction = MODEL.predict(final_features)[0]
        
        return jsonify({
            'predicted_price': f"${prediction:,.2f}"
        })

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({"error": str(e)}), 400


# --- Local Execution (Optional, but useful for testing) ---
# When hosting with Gunicorn/Render, this block is ignored, but it works
# for local testing via 'python app.py'.
if __name__ == "__main__":
    print("\n--- 🚀 Starting Flask Server for Local Testing ---")
    print("API available at: http://127.0.0.1:5000/predict")
    app.run(debug=True, port=5000)