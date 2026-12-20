"""Produce the aggregate-only public historical analysis from an authorized CSV."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.airsense.history import clean_observations,aggregate,summarise
parser=argparse.ArgumentParser()
parser.add_argument("--input",required=True,type=Path)
parser.add_argument("--output",type=Path,default=ROOT/"data/historical/daily_city_summary.csv")
if __name__=="__main__":
    args=parser.parse_args()
    result=aggregate(clean_observations(args.input))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False,float_format="%.8f")
    print(summarise(result))
