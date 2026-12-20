"""Portable launcher: real Flower server + ten independent city client processes."""
import argparse, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.airsense.config import CITIES

def main():
    p=argparse.ArgumentParser();p.add_argument("--task",choices=["pm25","aqi_group"],required=True);p.add_argument("--rounds",type=int,default=30);p.add_argument("--input",type=Path);p.add_argument("--output",type=Path,default=ROOT/"reports/federated_rerun");p.add_argument("--port",type=int,default=8090);a=p.parse_args()
    args=["--task",a.task,"--rounds",str(a.rounds),"--output",str(a.output.resolve()),"--address",f"127.0.0.1:{a.port}"]
    if a.input: args+=["--input",str(a.input.resolve())]
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    a.output.mkdir(parents=True,exist_ok=True); logs=a.output/"logs";logs.mkdir(exist_ok=True)
    procs=[]; streams=[]
    try:
        def launch(role,city=None):
            stream=(logs/f"{a.task}_{city or 'server'}.log").open("w");streams.append(stream)
            cmd=[sys.executable,"-m","federated.experiment",role,*args]
            if city:cmd+=["--city",city]
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);procs.append(proc);return proc
        server=launch("server");time.sleep(3)
        for c in CITIES:launch("client",c)
        deadline=time.monotonic()+max(180,a.rounds*10)
        while server.poll() is None:
            if any(proc.poll() not in (None,0) for proc in procs[1:]): raise RuntimeError("Flower client failed; inspect logs")
            if time.monotonic()>deadline: raise TimeoutError("Flower run timed out")
            time.sleep(.5)
        if server.returncode: raise RuntimeError("Flower server failed; inspect logs")
        print("Finished:",a.output/f"{a.task}_history.csv")
    finally:
        for proc in procs:
            if proc.poll() is None:proc.terminate()
        for proc in procs:
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        for stream in streams:stream.close()
if __name__=="__main__":main()
