import requests

ride = {
    "cylinders": 8,
    "displacement": 307,
    "horsepower": 130,
    "weight": 3504,
    "acceleration": 12,
    "model year": 70,
    "origin": 1
}

response = requests.post(
    "http://localhost:9696/predict",
    json=ride,
    headers={"Content-Type": "application/json"}
)

print("Status code:", response.status_code)
print("Response headers:", response.headers)
print("Raw response body:", repr(response.text))

try:
    # Guard JSON parsing behind checks
    if response.status_code == 200 and response.headers.get("Content-Type", "").startswith("application/json"):
        body = response.json()
        print("Parsed JSON:", body)
    else:
        print("Unable to parse JSON. Check status code and content type.")
except ValueError as e:
    print("JSON parsing failed:", e)