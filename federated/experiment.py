"""Flower legacy NumPyClient / FedAvg loopback server and city clients."""
import argparse, json, time
from pathlib import Path
import flwr as fl
import pandas as pd
from flwr.common import ndarrays_to_parameters
from .task import load_experiment,initialize,train_local,evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument("role",choices=["server","client"]);p.add_argument("--task",choices=["pm25","aqi_group"],required=True)
    p.add_argument("--input",type=Path);p.add_argument("--address",default="127.0.0.1:8090");p.add_argument("--city")
    p.add_argument("--rounds",type=int,default=30);p.add_argument("--output",type=Path,default=Path("reports/federated_rerun"));a=p.parse_args()
    if not a.address.startswith("127.0.0.1:"): p.error("Local simulation only; use 127.0.0.1:PORT")
    clients,xt,yt,shift,spread,weights=load_experiment(a.task,a.input)
    init=initialize(xt.shape[1],a.task)
    if a.role=="client":
        if a.city not in clients: p.error("Unknown/missing city")
        x,y=clients[a.city]
        class Client(fl.client.NumPyClient):
            def get_parameters(self,config): return init
            def fit(self,parameters,config):
                updated=train_local(parameters,x,y,a.task,weights,seed=42+int(config["round"]))
                return updated,len(x),{}
        fl.client.start_client(server_address=a.address,client=Client().to_client(),insecure=True)
    else:
        a.output.mkdir(parents=True,exist_ok=True); rows=[]
        def evaluate_fn(round_,parameters,config):
            m=evaluate(parameters,xt,yt,a.task,shift,spread)
            rows.append({"round":round_,**m})
            pd.DataFrame(rows).to_csv(a.output/f"{a.task}_history.csv",index=False)
            return m["rmse"] if a.task=="pm25" else m["log_loss"],m
        strategy=fl.server.strategy.FedAvg(fraction_fit=1.,fraction_evaluate=0.,min_fit_clients=len(clients),min_available_clients=len(clients),initial_parameters=ndarrays_to_parameters(init),evaluate_fn=evaluate_fn,on_fit_config_fn=lambda r:{"round":r},accept_failures=False)
        t=time.monotonic()
        fl.server.start_server(server_address=a.address,config=fl.server.ServerConfig(num_rounds=a.rounds,round_timeout=60),strategy=strategy)
        if not rows or rows[-1]["round"]!=a.rounds: raise RuntimeError("Run incomplete")
        (a.output/f"{a.task}_run.json").write_text(json.dumps({"source":"private_collected" if a.input else "synthetic_demo","client_count":len(clients),"rounds":a.rounds,"seconds":time.monotonic()-t,"protocol":"chronological train+validation / test, centralized shared preprocessing; simulated cities"},indent=2))
if __name__=="__main__": main()
