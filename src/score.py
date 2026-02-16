import json
import mlflow.sklearn
import pandas as pd

def init():
    global model
    model = mlflow.sklearn.load_model("model")

def run(raw_data):
    data = json.loads(raw_data)
    df = pd.DataFrame(data)
    prediction = model.predict(df)
    return prediction.tolist()
