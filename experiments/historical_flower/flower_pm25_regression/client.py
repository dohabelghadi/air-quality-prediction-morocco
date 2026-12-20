
import argparse
from pathlib import Path

import flwr as fl

from task import load_data, init_params, train_local, evaluate

ROOT = Path(__file__).resolve().parents[1]

class PM25Client(fl.client.NumPyClient):
    def __init__(self, city: str):
        self.city = city
        self.data = load_data(ROOT, city=city)
        self.params = init_params(self.data["X_train"].shape[1])

    def get_parameters(self, config):
        return self.params

    def fit(self, parameters, config):
        self.params = [p.copy() for p in parameters]
        epochs = int(config.get("local_epochs", 2))
        lr = float(config.get("lr", 0.02))
        batch_size = int(config.get("batch_size", 64))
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
            self.data["y_train_original"],
            self.data["y_mean"],
            self.data["y_std"],
        )
        metrics = {f"train_{k}": float(v) for k, v in metrics.items()}
        metrics["city"] = self.city
        return self.params, len(self.data["X_train"]), metrics

    def evaluate(self, parameters, config):
        self.params = [p.copy() for p in parameters]
        metrics = evaluate(
            self.params,
            self.data["X_test"],
            self.data["y_test_original"],
            self.data["y_mean"],
            self.data["y_std"],
        )
        loss = float(metrics["rmse"])
        metrics = {f"test_{k}": float(v) for k, v in metrics.items()}
        metrics["city"] = self.city
        return loss, len(self.data["X_test"]), metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, required=True, help="City/client name, e.g. Agadir")
    parser.add_argument("--server", type=str, default="127.0.0.1:8090")
    args = parser.parse_args()

    client = PM25Client(args.city)
    print(f"Starting PM2.5 Flower client for city={args.city}")
    fl.client.start_client(server_address=args.server, client=client.to_client())

if __name__ == "__main__":
    main()
