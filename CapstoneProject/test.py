import requests

ride = {
    "cylinders": 8,
    "displacement": 307,
    "horsepower": 130,
    "weight": 3504,
    "acceleration": 12,
    "model_year": 70,
    "origin": 1
}

url = 'http://localhost:9696/predict'
response = requests.post(url, json=ride)
print("Prediction response:", response.json())