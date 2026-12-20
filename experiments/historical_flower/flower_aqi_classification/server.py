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


# Changed from 8081 to 8092 because Windows blocked 8081
SERVER_ADDRESS = "127.0.0.1:8092"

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
    print("Starting Flower AQI classification server")
    print("Expected clients:", EXPECTED_CLIENTS)
    print("Server address:", SERVER_ADDRESS)

    # The server loads the global test set only for evaluation.
    # Each Flower client loads only its own city data.
    data = load_data(ROOT, city=None)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    input_dim = X_train.shape[1]

    # Number of classes can be inferred from training labels.
    # In our corrected AQI task, original classes are encoded internally.
    n_classes = len(sorted(pd.Series(data["y_train"]).unique()))

    initial_ndarrays = init_params(input_dim, n_classes)

    print("Input dimension:", input_dim)
    print("Number of classes:", n_classes)
    print("Number of model parameter arrays:", len(initial_ndarrays))

    server_history = []

    def evaluate_fn(server_round, parameters, config):
        # In this Flower version, parameters already arrives as a list of NumPy arrays.
        ndarrays = parameters

        metrics = evaluate(
            ndarrays,
            X_test,
            y_test,
        )

        # For classification, Flower expects a loss value.
        # We use log_loss if available, otherwise 1 - macro F1.
        if "log_loss" in metrics:
            loss = float(metrics["log_loss"])
        else:
            loss = float(1.0 - metrics["f1_macro"])

        row = {
            "round": int(server_round),
            "test_accuracy": float(metrics.get("accuracy", 0.0)),
            "test_balanced_accuracy": float(metrics.get("balanced_accuracy", 0.0)),
            "test_precision_macro": float(metrics.get("precision_macro", 0.0)),
            "test_recall_macro": float(metrics.get("recall_macro", 0.0)),
            "test_f1_macro": float(metrics.get("f1_macro", 0.0)),
            "test_f1_weighted": float(metrics.get("f1_weighted", 0.0)),
            "test_log_loss": float(metrics.get("log_loss", loss)),
        }

        server_history.append(row)

        pd.DataFrame(server_history).to_csv(
            TABLES_DIR / "05_flower_aqi_server_history.csv",
            index=False,
        )

        print(
            f"Server evaluation round {server_round:02d} | "
            f"test acc={row['test_accuracy']:.4f} | "
            f"balanced acc={row['test_balanced_accuracy']:.4f} | "
            f"macro F1={row['test_f1_macro']:.4f}"
        )

        return loss, {
            "accuracy": row["test_accuracy"],
            "balanced_accuracy": row["test_balanced_accuracy"],
            "precision_macro": row["test_precision_macro"],
            "recall_macro": row["test_recall_macro"],
            "f1_macro": row["test_f1_macro"],
            "f1_weighted": row["test_f1_weighted"],
            "log_loss": row["test_log_loss"],
        }

    def fit_config(server_round):
        return {
            "local_epochs": 2,
            "lr": 0.01,
            "batch_size": 64,
            "weighted_loss": True,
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

    print("Flower AQI classification training finished.")
    print("Training time:", training_time, "seconds")

    if server_history:
        final_metrics = server_history[-1]
        final_metrics["training_time_sec"] = float(training_time)

        pd.DataFrame([final_metrics]).to_csv(
            TABLES_DIR / "05_flower_aqi_final_metrics.csv",
            index=False,
        )

        print("Final metrics saved.")

    with open(TABLES_DIR / "05_flower_aqi_history_object.txt", "w", encoding="utf-8") as f:
        f.write(str(history))

    print("Flower history saved.")


if __name__ == "__main__":
    main()