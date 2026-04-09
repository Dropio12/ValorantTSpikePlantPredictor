import requests
import json

url = "http://localhost:8000/predict"
data = {
    "map": "bind",
    "t_score": 5,
    "ct_score": 5,
    "t_loadout_total": 4500,
    "rounds": [
        {"site": "A", "outcome": "T", "had_plant": True, "first_kill_time_ms": 30000},
        {"site": "B", "outcome": "CT", "had_plant": True, "first_kill_time_ms": 45000},
        {"site": "A", "outcome": "T", "had_plant": True, "first_kill_time_ms": 25000}
    ]
}

try:
    response = requests.post(url, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"Error: {e}")
