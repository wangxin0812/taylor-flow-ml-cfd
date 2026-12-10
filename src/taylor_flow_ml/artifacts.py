"""Names and locations shared by all command-line tools and notebooks."""
from pathlib import Path

FEATURE_COLUMNS = ['logRe', 'logCa', 'logLam', 'logPhi', 'logChi']
TARGET_DIRECTORIES = {
    'Ll_star': 'liquid_slug_length',
    'Lg_star': 'gas_bubble_length',
    'Lsum_star': 'unit_cell_length',
}

def repository_root():
    return Path(__file__).resolve().parents[2]

def target_directory(target):
    if target in TARGET_DIRECTORIES:
        return TARGET_DIRECTORIES[target]
    if target in TARGET_DIRECTORIES.values():
        return target
    raise ValueError(f'Unknown regression target: {target}')

def model_code(name):
    key=str(name).strip().lower().replace('-', '_')
    return {'svr':'svr_rbf', 'svc':'svc_rbf', 'lr':'logit',
            'logisticregression':'logit', 'rr':'ridge', 'rfr':'rf',
            'rfc':'rf', 'dtc':'dt', 'xgbc':'xgb'}.get(key,key)

def model_path(root, task, name, target=None):
    if task=='regression':
        return Path(root)/'models'/'regression'/target_directory(target)/(model_code(name)+'.joblib')
    if task=='classification':
        return Path(root)/'models'/'classification'/'internal_circulation'/(model_code(name)+'.joblib')
    raise ValueError(task)

def result_path(root, kind, target=None):
    stem=target_directory(target) if target else 'internal_circulation'
    return Path(root)/'results'/kind/(stem+'.csv')
