"""Predict gas-bubble, liquid-slug and unit-cell lengths using saved pipelines."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import joblib
import numpy as np
import pandas as pd
from taylor_flow_ml.artifacts import FEATURE_COLUMNS, TARGET_DIRECTORIES, model_path, repository_root
from taylor_flow_ml.features import build_dimensionless_dataset

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=repository_root()/'data/raw/simulation_measurements.csv')
    parser.add_argument('--output',type=Path,default=repository_root()/'runs/predictions/length_predictions.csv')
    parser.add_argument('--artifact-root',type=Path,default=repository_root())
    parser.add_argument('--model',default='svr_rbf',help='Model abbreviation; default: svr_rbf for all three targets.')
    args=parser.parse_args()
    raw=pd.read_excel(args.input) if args.input.suffix.lower()=='.xlsx' else pd.read_csv(args.input)
    columns=['LL(m)','LG(m)','V(pa·s)','ST(N/m)','QL(ml/min)','QG(ml/min)']
    missing=[c for c in columns if c not in raw]
    if missing:raise ValueError('Missing input columns: '+', '.join(missing))
    feature_input=raw.copy()
    for c in ['LL(um)','LG(um)']:
        if c not in feature_input:feature_input[c]=np.nan
    if 'type' not in feature_input:feature_input['type']='UNLABELED'
    features=build_dimensionless_dataset(feature_input)[FEATURE_COLUMNS]
    result=raw[columns].copy()
    for target,label in TARGET_DIRECTORIES.items():
        model=joblib.load(model_path(args.artifact_root,'regression',args.model,target))
        values=np.exp(model.predict(features))
        result[label+'_dimensionless']=values
        result[label+'_um']=values*(raw['LL(m)'].to_numpy()+1e-12)*1e6
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False)
    print(f'Wrote {len(result)} predictions: {args.output}')

if __name__=='__main__':main()
