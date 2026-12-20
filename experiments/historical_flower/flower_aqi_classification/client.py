import argparse
from pathlib import Path

import flwr as fl
import numpy as np

from task import load_data, init_params, train_local, evaluate


ROOT = Path(__file__).resolve().parents[1]


class AQIClient(fl.client.NumPyClient):
    def __init__(self, city: str):
        self.city = city
        self.data = load_data(ROOT, city=city)

        input_dim = self.data["X_train"].shape[1]
        n_classes = len(sorted(np.unique(self.data["y_train"])))

        self.params = init_params(input_dim, n_classes)

        print(f"Client city: {self.city}")
        print("Train shape:", self.data["X_train"].shape)
        print("Test shape:", self.data["X_test"].shape)
        print("Classes in train:", sorted(np.unique(self.data["y_train"]).tolist()))
        print("Classes in test:", sorted(np.unique(self.data["y_test"]).tolist()))

    def get_parameters(self, config):
        return self.params

    def fit(self, parameters, config):
        self.params = [p.copy() for p in parameters]

        epochs = int(config.get("local_epochs", 2))
        lr = float(config.get("lr", 0.01))
        batch_size = int(config.get("batch_size", 64))
        weighted_loss = bool(config.get("weighted_loss", True))

        # Some versions of task.py support weighted_loss, some do not.
        # This try/except makes the client robust.
        try:
            self.params = train_local(
                self.params,
                self.data["X_train"],
                self.data["y_train"],
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                weighted_loss=weighted_loss,
            )
        except TypeError:
            self.params = train_local(
                self.params,
                self.data["X_train"],
                self.data["y_train"],
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
            )

        metrics = evaluate(
            self.params,
            self.data["X_train"],
            self.data["y_train"],
        )

        client_metrics = {f"train_{k}": float(v) for k, v in metrics.items()}
        client_metrics["city"] = self.city

        return self.params, len(self.data["X_train"]), client_metrics

    def evaluate(self, parameters, config):
        self.params = [p.copy() for p in parameters]

        metrics = evaluate(
            self.params,
            self.data["X_test"],
            self.data["y_test"],
        )

        if "log_loss" in metrics:
            loss = float(metrics["log_loss"])
        else:
            loss = float(1.0 - metrics["f1_macro"])

        client_metrics = {f"test_{k}": float(v) for k, v in metrics.items()}
        client_metrics["city"] = self.city

        return loss, len(self.data["X_test"]), client_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, required=True, help="City/client name, e.g. Agadir")
    parser.add_argument("--server", type=str, default="127.0.0.1:8092")
    args = parser.parse_args()

    print(f"Starting AQI Flower client for city={args.city}")
    print(f"Connecting to server: {args.server}")

    fl.client.start_client(
        server_address=args.server,
        client=AQIClient(args.city).to_client(),
    )


if __name__ == "__main__":
    main()