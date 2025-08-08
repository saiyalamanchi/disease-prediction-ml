# Disease Prediction (Demo)

This repository is a lightweight, GitHub-ready demo of the Disease Prediction project (no DB).
No prebuilt model found — created placeholder model bundle.

## Files
- `best_model.joblib` — serialized model bundle (model + mappings + top_features)
- `app.py` — FastAPI app exposing a /predict endpoint
- `train_model.py` — retrain from Prototype.csv
- `test_client.py` — quick client to hit the API
- `sample_input.json` — example input
- `requirements.txt` — Python packages

## Quick run
1. Install dependencies:
   pip install -r requirements.txt
2. Start the API:
   uvicorn app:app --reload
3. Open: http://127.0.0.1:8000/docs
4. Test with sample_input.json or using test_client.py

## Notes
- If you have the original `Prototype.csv`, place it in the repo root and run `python train_model.py` to retrain and produce a real model.
