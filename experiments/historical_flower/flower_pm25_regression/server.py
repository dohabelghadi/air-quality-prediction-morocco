from pathlib import Path
import time

import flwr as fl
import pandas as pd
from flwr.common import ndarrays_to_parameters

from task import load_data, init_params, evaluate


ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "reports" / "tables"
MODELS_DIR = ROOT / "models"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


SERVER_ADDRESS = "127.0.0.1:8090"

EXPECTED_CLIENTS = [
    "Agadir",
    "Casablanca",
    "Fes",
    "Kenitra",
    "Marrakech",
    "Meknes",
    "Oujda",
    "Rabat",
    "Tangier",
    "Tetouan",
]


def main():
    print("Starting Flower PM2.5 regression server")
    print("Expected clients:", EXPECTED_CLIENTS)
    print("Server address:", SERVER_ADDRESS)

    # Load centralized test data on the server.
    # Each client will only load its own local city data.
    data = load_data(ROOT, city=None)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_test_original = data["y_test_original"]
    y_mean = data["y_mean"]
    y_std = data["y_std"]

    input_dim = X_train.shape[1]
    initial_ndarrays = init_params(input_dim)

    print("Input dimension:", input_dim)
    print("Number of model parameter arrays:", len(initial_ndarrays))

    server_history = []

    def evaluate_fn(server_round, parameters, config):
        # IMPORTANT:
        # In your Flower version, parameters already arrives as a list of NumPy arrays.
        # So we do not use parameters_to_ndarrays here.
        ndarrays = parameters

        metrics = evaluate(
            ndarrays,
            X_test,
            y_test_original,
            y_mean,
            y_std,
        )

        loss = float(metrics["rmse"])

        row = {
            "round": int(server_round),
            "test_mae": float(metrics["mae"]),
            "test_rmse": float(metrics["rmse"]),
            "test_r2": float(metrics["r2"]),
        }

        server_history.append(row)

        pd.DataFrame(server_history).to_csv(
            TABLES_DIR / "04_flower_pm25_server_history.csv",
            index=False,
        )

        print(
            f"Server evaluation round {server_round:02d} | "
            f"test MAE={metrics['mae']:.4f} | "
            f"test RMSE={metrics['rmse']:.4f} | "
            f"test R2={metrics['r2']:.4f}"
        )

        return loss, {
            "mae": float(metrics["mae"]),
            "rmse": float(metrics["rmse"]),
            "r2": float(metrics["r2"]),
        }

    def fit_config(server_round):
        return {
            "local_epochs": 2,
            "lr": 0.02,
            "batch_size": 64,
        }

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=len(EXPECTED_CLIENTS),
        min_evaluate_clients=len(EXPECTED_CLIENTS),
        min_available_clients=len(EXPECTED_CLIENTS),
        initial_parameters=ndarrays_to_parameters(initial_ndarrays),
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=fit_config,
    )

    start_time = time.time()

    history = fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=30),
        strategy=strategy,
    )

    training_time = time.time() - start_time

    print("Flower PM2.5 training finished.")
    print("Training time:", training_time, "seconds")

    if server_history:
        final_metrics = server_history[-1]
        final_metrics["training_time_sec"] = float(training_time)

        pd.DataFrame([final_metrics]).to_csv(
            TABLES_DIR / "04_flower_pm25_final_metrics.csv",
            index=False,
        )

        print("Final metrics saved.")

    with open(TABLES_DIR / "04_flower_pm25_history_object.txt", "w", encoding="utf-8") as f:
        f.write(str(history))

    print("Flower history saved.")


if __name__ == "__main__":
    main()