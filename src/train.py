import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def main():
    data = pd.read_csv("../data/sorvete_vendas.csv")

    X = data[["temperatura"]]
    y = data["vendas"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()

    with mlflow.start_run():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mse = mean_squared_error(y_test, preds)

        mlflow.log_metric("mse", mse)
        mlflow.sklearn.log_model(model, "model")

        print("Modelo treinado com sucesso")
        print(f"MSE: {mse}")

if __name__ == "__main__":
    main()
