"""Convert a working output folder into normalized repository artifacts."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from taylor_flow_ml.export_outputs import export_training_outputs

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('working_outputs',type=Path)
    p.add_argument('output_dir',type=Path)
    a=p.parse_args()
    print('Exported files:',len(export_training_outputs(a.working_outputs,a.output_dir)))
