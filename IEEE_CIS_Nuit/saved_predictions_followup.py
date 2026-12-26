"""Métriques complémentaires sur les 40 prédictions déjà figées.
Aucun entraînement, aucune ouverture des fichiers de données de test.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (roc_curve, average_precision_score, roc_auc_score,
                             brier_score_loss, log_loss)
from ieee_common import root, sha, digest, atomic_csv, atomic_dump, SEEDS
from run_ieee_night import acquire_lock

EXPECTED={'ULB_Revised': ('TabM_PLE','CatBoost_Balanced','MLP','LR_balanced_audit'),
          'IEEE_CIS': ('TabM_PLE_Full','CatBoost_Balanced','MLP_weighted','LR_standard')}

def recall_at_fpr(y,p,target=.01):
    # Point empirique le plus favorable respectant FPR <= cible. Les égalités
    # de score sont traitées ensemble par roc_curve. Pas d'interpolation.
    fpr,tpr,thresholds=roc_curve(y,p,drop_intermediate=False)
    ix=np.flatnonzero(fpr<=target+1e-12)
    j=ix[np.argmax(tpr[ix])]
    return dict(recall_at_1pct_fpr=float(tpr[j]),achieved_fpr=float(fpr[j]))

def metric_row(y,p):
    return dict(AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),
                Brier=brier_score_loss(y,p),LogLoss=log_loss(y,p,labels=[0,1]),
                **recall_at_fpr(y,p))

def run_saved_predictions():
    R=root();src=R/'Results'/'Final_Test';out=R/'Results'/'Final_Test_Complements_Initial'
    out.mkdir(parents=True,exist_ok=True)
    with acquire_lock(out/'analysis.lock'):
        marker=json.loads((src/'completed.json').read_text(encoding='utf-8'))
        assert marker['schema']=='final_test_completed_v1' and marker['models']==8 and marker['predictions']==40
        signature=marker['run_signature']; hashes={};rows=[]
        for ds,models in EXPECTED.items():
            anchor_ids=None;anchor_y=None
            for seed in SEEDS:
                calibrated={}
                for name in models:
                    p=src/'Predictions'/ds/name/f'seed_{seed}.pkl'
                    key=p.relative_to(src).as_posix();actual=sha(p)
                    if actual!=marker['sha256'][key] or actual!=p.with_suffix('.sha256').read_text(encoding='ascii').strip():
                        raise RuntimeError(f'Prédictions historiques modifiées : {p}')
                    hashes[key]=actual;rec=joblib.load(p)
                    assert rec['run_signature']==signature and rec['dataset']==ds and rec['model']==name and rec['seed']==seed
                    ids=np.asarray(rec['ids']);y=np.asarray(rec['y'],dtype=np.int64)
                    assert len(ids)==len(y)==len(np.unique(ids)) and set(np.unique(y))=={0,1}
                    if anchor_ids is None:anchor_ids=ids;anchor_y=y
                    assert np.array_equal(ids,anchor_ids) and np.array_equal(y,anchor_y)
                    assert (len(y),int(y.sum()))==({'ULB_Revised':(42561,52),'IEEE_CIS':(88581,3083)}[ds])
                    for mode in ('raw','platt_cv'):
                        q=np.asarray(rec[mode],dtype=float).reshape(-1)
                        assert len(q)==len(y) and np.isfinite(q).all() and np.all((q>=0)&(q<=1))
                        rows.append(dict(dataset=ds,model=name,seed=seed,score=mode,**metric_row(y,q)))
                        if mode=='platt_cv':calibrated[name]=q
                q=.5*calibrated[models[0]]+.5*calibrated[models[1]]
                rows.append(dict(dataset=ds,model='Ensemble_TabM_CatBoost_initial',seed=seed,score='platt_cv',**metric_row(y,q)))
        assert len(rows)==90 and len(hashes)==40
        manifest=dict(version='saved_predictions_complements_v1', source_signature=signature,
                      source_marker_sha=sha(src/'completed.json'), hashes=hashes, code=sha(Path(__file__)),
                      ensemble='moyenne 0.5/0.5 par graine des scores Platt CV historiques',
                      recall='rappel ROC empirique à FPR <= 1%, sans interpolation')
        mp=out/'run_manifest.pkl'
        if mp.exists() and joblib.load(mp)!=manifest:raise RuntimeError('Manifeste différent.')
        atomic_dump(manifest,mp)
        table=pd.DataFrame(rows)
        summary=table.groupby(['dataset','model','score'],sort=False)[['AP','ROC_AUC','Brier','LogLoss','recall_at_1pct_fpr','achieved_fpr']].agg(['mean','std'])
        summary.columns=['_'.join(x) for x in summary.columns];summary=summary.reset_index()
        atomic_csv(table,out/'metrics_by_seed.csv');atomic_csv(summary,out/'summary.csv')
        print('Analyse terminée à partir des 40 prédictions initiales. Aucun modèle entraîné et aucun fichier de données test ouvert.')
        return summary
