#Load packages
from flask import Flask, request, jsonify
import mlflow.pyfunc
import pandas as pd

# Set MLflow tracking URI to server endpoint
mlflow.set_tracking_uri("http://localhost:5000")

model = mlflow.pyfunc.load_model("models:/MPG_Estimator/8")  # Example URI

# Prepare features
def prepare_features(ride):
    # Extract relevant features from the incoming JSON
    features = {
        'cylinders': ride['cylinders'],
        'displacement': ride['displacement'],
        'horsepower': ride['horsepower'],
        'weight': ride['weight'],
        'acceleration': ride['acceleration'],
        'model year': ride['model year'],
        'origin': ride['origin']
    }
    return pd.DataFrame([features])

# Prediction
def predict(features_df):
    preds = model.predict(features_df)
    return float(preds[0])

# API Call
app = Flask('mpg-predictor-app')

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    ride = request.get_json()

    # Prepare features for prediction
    features_df = prepare_features(ride)
    features_df = features_df.astype('float64')
    pred = predict(features_df)

    # Return the prediction as a JSON response
    result = {
        'predicted_mpg': pred
    }

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)
