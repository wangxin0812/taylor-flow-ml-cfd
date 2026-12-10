"""Regenerate dimensionless data and grouped train/test CSV files."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from taylor_flow_ml.features import build_dimensionless_dataset
from taylor_flow_ml.artifacts import repository_root

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=repository_root()/'data/raw/simulation_measurements.csv')
    parser.add_argument('--output-dir',type=Path,default=repository_root()/'runs/prepared_data')
    args=parser.parse_args()
    raw=pd.read_excel(args.input) if args.input.suffix.lower()=='.xlsx' else pd.read_csv(args.input)
    dim=build_dimensionless_dataset(raw)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=0).split(dim,groups=dim.group_id))
    for name,frame in [('data/processed/dimensionless_dataset.csv',dim),
                       ('data/splits/train.csv',dim.iloc[tr]),('data/splits/test.csv',dim.iloc[te])]:
        output=args.output_dir/name
        output.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(output,index=False)
    print(f'Wrote {len(dim)} records; train={len(tr)}; test={len(te)}: {args.output_dir}')

if __name__=='__main__':main()
