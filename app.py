
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, pandas as pd

bundle = joblib.load("best_model.joblib")
model = bundle['model']
top_features = bundle['top_features']
int_to_label = bundle['int_to_label']

app = FastAPI(title="Disease Prediction API (demo)")

class SymptomsInput(BaseModel):
    symptoms: dict

@app.post("/predict")
def predict_disease(data: SymptomsInput):
    input_df = pd.DataFrame([data.symptoms])
    for feat in top_features:
        if feat not in input_df.columns:
            input_df[feat] = 0
    input_df = input_df[top_features]
    pred_int = model.predict(input_df)[0]
    disease = int_to_label.get(int(pred_int), str(pred_int))
    return {"predicted_disease": disease}
