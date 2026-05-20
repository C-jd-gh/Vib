import requests


BASE_URL = "http://127.0.0.1:5000"

sample = {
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

config_response = requests.post(
    f"{BASE_URL}/collect/config",
    json={"label": "正常", "batch_note": "接口测试", "enabled": True},
    timeout=10,
)
print(config_response.status_code)
print(config_response.text)

collect_response = requests.post(f"{BASE_URL}/collect", json=sample, timeout=10)
print(collect_response.status_code)
print(collect_response.text)
