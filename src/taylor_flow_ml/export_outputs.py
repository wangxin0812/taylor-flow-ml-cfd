"""Export original notebook outputs to the repository's normalized layout."""
from pathlib import Path
import re
import shutil
import pandas as pd
from .artifacts import model_path, result_path, target_directory, model_code

def destination_for_output(relative_path):
    p=Path(relative_path)
    name=p.name
    if p.suffix=='.xlsx':
        known={
            'dimensionless_dataset.xlsx':'data/processed/dimensionless_dataset.csv',
            'train_split.xlsx':'data/splits/train.csv',
            'test_split.xlsx':'data/splits/test.csv',
        }
        if name in known:return Path(known[name])
        for target in ['Ll_star','Lg_star','Lsum_star']:
            stem=target_directory(target)
            for prefix,folder,suffix in [('metrics_reg_','metrics','_tuned.xlsx'),
                                         ('preds_reg_','predictions','_tuned.xlsx'),
                                         ('tuning_reg_','hyperparameters','_bestparams.xlsx')]:
                if name==prefix+target+suffix:return Path('results')/folder/(stem+'.csv')
            prefix='cv_results_reg_'+target+'_'
            if name.startswith(prefix):
                return Path('results/cross_validation')/stem/(model_code(name[len(prefix):-5])+'.csv')
        for old,folder in [('metrics_cls_tuned.xlsx','metrics'),
                           ('preds_cls_tuned.xlsx','predictions'),
                           ('tuning_cls_bestparams.xlsx','hyperparameters')]:
            if name==old:return Path('results')/folder/'internal_circulation.csv'
        if name.startswith('cv_results_cls_'):
            return Path('results/cross_validation/internal_circulation')/(model_code(name[len('cv_results_cls_'):-5])+'.csv')
    if p.suffix=='.joblib':
        for target in ['Ll_star','Lg_star','Lsum_star']:
            prefix='model_reg_'+target+'_'
            if name.startswith(prefix):
                return model_path(Path('.'),'regression',name[len(prefix):-len('_tuned.joblib')],target)
        if name.startswith('model_cls_'):
            return model_path(Path('.'),'classification',name[len('model_cls_'):-len('_tuned.joblib')])
    if p.suffix.lower() in ['.png','.pdf','.svg']:
        category={'02_corr':'correlation','04_models':'model_evaluation',
                  '05_shap':'shap','06_extra_figs':'diagnostics'}[p.parts[0]]
        parts=[re.sub(r'[^a-z0-9_.-]+','_',x.lower()) for x in p.parts[1:]]
        return Path('results/figures')/category/Path(*parts)
    raise ValueError(f'Unrecognized output artifact: {p}')

def export_training_outputs(workspace, destination):
    workspace=Path(workspace)
    destination=Path(destination)
    rows=[]
    for source in sorted(workspace.rglob('*')):
        if not source.is_file() or source.suffix not in ['.xlsx','.joblib','.png','.pdf','.svg']:
            continue
        relative=source.relative_to(workspace)
        output=destination/destination_for_output(relative)
        output.parent.mkdir(parents=True,exist_ok=True)
        if source.suffix=='.xlsx':
            pd.read_excel(source).to_csv(output,index=False)
        else:shutil.copyfile(source,output)
        rows.append({'working_path':relative.as_posix(),'exported_path':output.relative_to(destination).as_posix()})
    (destination/'results').mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(destination/'results/training_output_index.csv',index=False)
    return rows
