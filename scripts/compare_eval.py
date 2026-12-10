import argparse
import sys
import json
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation.runner import RUNS
from evaluation.compare import compare

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('baseline','candidate'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    print(json.dumps(compare(RUNS/args.baseline,RUNS/args.candidate),indent=2))
