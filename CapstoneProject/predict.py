# Load packages
import pickle
from flask import Flask, request, jsonify
import pandas as pd

# Load the trained model
with open('best_model.bin', 'rb') as f_in:
    model = pickle.load(f_in)

# Prepare features
def prepare_features(ride):
    # Extract relevant features from the incoming JSON
    features = {
        'cylinders': ride['cylinders'],
        'displacement': ride['displacement'],
        'horsepower': ride['horsepower'],
        'weight': ride['weight'],
        'acceleration': ride['acceleration'],
        'model_year': ride['model_year'],
        'origin': ride['origin']
    }
    return pd.DataFrame([features])

# Prediction
def predict(features_df):
    preds = model.predict(features_df)
    return float(preds[0])

# API Call
app = Flask('mpg-prediction')

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    ride = request.get_json()

    # Prepare features for prediction
    features_df = prepare_features(ride)
    pred = predict(features_df)

    # Return the prediction as a JSON response
    result = {
        'predicted_mpg': pred
    }

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)
