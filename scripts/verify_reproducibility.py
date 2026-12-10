"""Check normalized data, archived pipelines and VOF image integrity without refitting."""
from pathlib import Path
import argparse
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, roc_auc_score
from taylor_flow_ml.artifacts import FEATURE_COLUMNS, result_path, repository_root
from taylor_flow_ml.features import build_dimensionless_dataset

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root',type=Path,default=repository_root())
    parser.add_argument('--skip-images',action='store_true')
    args=parser.parse_args()
    root=args.artifact_root.resolve()
    if sklearn.__version__!='1.7.2':
        raise RuntimeError('Use scikit-learn==1.7.2 with the archived pipelines.')
    raw=pd.read_csv(root/'data/raw/simulation_measurements.csv')
    actual=pd.read_csv(root/'data/processed/dimensionless_dataset.csv')
    rebuilt=build_dimensionless_dataset(raw)
    pd.testing.assert_frame_equal(rebuilt,actual,check_exact=False,rtol=1e-12,atol=1e-12)
    tr=pd.read_csv(root/'data/splits/train.csv')
    te=pd.read_csv(root/'data/splits/test.csv')
    i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=0).split(actual,groups=actual.group_id))
    pd.testing.assert_frame_equal(actual.iloc[i].reset_index(drop=True),tr,check_exact=False)
    pd.testing.assert_frame_equal(actual.iloc[j].reset_index(drop=True),te,check_exact=False)
    assert not set(tr.group_id)&set(te.group_id)
    registry=pd.read_csv(root/'models/model_registry.csv')
    assert len(registry)==24
    differences=[]
    for row in registry.itertuples(index=False):
        pipeline=joblib.load(root/row.model_path)
        target=None if row.task=='classification' else row.original_target
        metrics=pd.read_csv(result_path(root,'metrics',target)).set_index('model').loc[row.original_model]
        saved=None if target is None else pd.read_csv(result_path(root,'predictions',target))
        for split,frame in [('train',tr),('test',te)]:
            if target is None:
                value=roc_auc_score(frame.y_circulation,pipeline.predict_proba(frame[FEATURE_COLUMNS])[:,1])
                expected=metrics[split+'_ROC_AUC']
            else:
                prediction=np.exp(pipeline.predict(frame[FEATURE_COLUMNS]))
                value=r2_score(frame[target],prediction)
                expected=metrics[split+'_R2']
                stored=saved[(saved.model==row.original_model)&(saved.split==split)].y_pred.to_numpy()
                np.testing.assert_allclose(prediction,stored,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(value,expected,rtol=1e-6,atol=1e-7)
            differences.append(abs(value-expected))
        assert hashlib.sha256((root/row.model_path).read_bytes()).hexdigest()==row.sha256
    count=0
    if not args.skip_images:
        index=pd.read_csv(root/'data/metadata/vof_image_manifest.csv',keep_default_na=False)
        assert len(index)==596 and index.new_path.nunique()==596
        for row in index.itertuples(index=False):
            assert hashlib.sha256((root/row.new_path).read_bytes()).hexdigest()==row.sha256,row.new_path
            count+=1
    print(f'PASS: data construction; 107/36 grouped split; {len(registry)} models; 48 metric checks; {count} images.')
    print('Maximum metric difference:',max(differences))

if __name__=='__main__':main()
