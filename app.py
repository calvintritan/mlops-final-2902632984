import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("model.joblib")


class Machine(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(m: Machine):
    X = pd.DataFrame([m.model_dump()])
    return {
        "prediction": int(model.predict(X)[0]),
        "probability_failure": float(model.predict_proba(X)[0][1]),
    }
