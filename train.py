import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BEST_N_ESTIMATORS = 300
BEST_MAX_DEPTH = None
BEST_RANDOM_STATE = 42

FEATURES = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]


def load_data():
    base_dir = Path(__file__).parent
    df = pd.read_csv(base_dir / "data" / "ai4i2020.csv")
    df = df.rename(columns={
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    })
    X = df[FEATURES]
    y = df["Machine failure"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=BEST_N_ESTIMATORS,
        max_depth=BEST_MAX_DEPTH,
        random_state=BEST_RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
    }
    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Training completed!")
    print(metrics)


if __name__ == "__main__":
    main()
