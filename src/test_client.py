import requests


URL = "http://127.0.0.1:5000/predict"

data = {
    "max": 0.1200,
    "min": -0.1000,
    "mean": 0.0100,
    "sd": 0.0300,
    "rms": 0.0400,
    "skewness": 0.1500,
    "kurtosis": 3.2000,
    "crest": 2.8000,
    "form": 1.4000,
}

response = requests.post(URL, json=data, timeout=10)
print(response.status_code)
print(response.text)
