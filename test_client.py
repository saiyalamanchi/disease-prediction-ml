import requests
SAMPLE = {"symptoms": {"sym1":1, "sym2":0, "sym3":0}}
resp = requests.post("http://127.0.0.1:8000/predict", json=SAMPLE)
print(resp.status_code, resp.json())
