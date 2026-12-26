"""Nouvelle recherche CatBoost, indépendante des résultats historiques.
Évaluation Optuna et calibration exclusivement sur les folds de développement.
Aucune lecture du jeu de test dans ce module.
"""
from pathlib import Path
import gc
import os
import time
import importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score
from ieee_common import (root, sha, digest, atomic_dump, atomic_csv, load_folds,
                         load_base, trial_study, evaluate_scores, cat_frame,
                         SEEDS, N_TRIALS, THREADS)
import ieee_common as legacy
from run_ieee_night import acquire_lock

NAME = 'CatBoost_Balanced_Full'
MAX_ITER = 4000
PATIENCE = 100
PERIOD = 10
SPACE = dict(depth=[4, 9], learning_rate=[0.005, 0.2], l2_leaf_reg=[0.1, 50.0],
             random_strength=[0.001, 5.0], bagging_temperature=[0.0, 3.0],
             border_count=[64, 128, 254])

def reference(res):
    from catboost import CatBoostClassifier
    folder = res / 'CatBoost_Balanced'
    cfg = joblib.load(folder / 'best_config.pkl')
    done = joblib.load(folder / 'completed.pkl')
    assert done['config'] == cfg and done['models'] == len(SEEDS)
    p = dict(cfg['params'])
    model = CatBoostClassifier()
    model.load_model(str(folder / 'catboost_seed_42.cbm'))
    p['border_count'] = int(model.get_all_params()['border_count'])
    if set(p) != set(SPACE) or p['border_count'] not in SPACE['border_count']:
        raise ValueError(f'Configuration historique incompatible avec le nouvel espace : {p}')
    for k in SPACE:
        if k != 'border_count' and not SPACE[k][0] <= p[k] <= SPACE[k][1]:
            raise ValueError(f'Paramètre historique hors espace : {k}={p[k]}')
    return p

def parameters(p, seed, iterations):
    return dict(**p, iterations=int(iterations), loss_function='Logloss',
                eval_metric='PRAUC:type=Classic;use_weights=False',
                auto_class_weights='Balanced', task_type='CPU', thread_count=THREADS,
                random_seed=seed, verbose=False, allow_writing_files=False,
                bootstrap_type='Bayesian')

def pools(d, part):
    from catboost import Pool
    return Pool(cat_frame(d,part), label=d[f'y_{part}'], cat_features=d['feature_names_cat'][:6])

def suggest(trial):
    return dict(depth=trial.suggest_int('depth', *SPACE['depth']),
                learning_rate=trial.suggest_float('learning_rate', *SPACE['learning_rate'], log=True),
                l2_leaf_reg=trial.suggest_float('l2_leaf_reg', *SPACE['l2_leaf_reg'], log=True),
                random_strength=trial.suggest_float('random_strength', *SPACE['random_strength'], log=True),
                bagging_temperature=trial.suggest_float('bagging_temperature', *SPACE['bagging_temperature']),
                border_count=trial.suggest_categorical('border_count', SPACE['border_count']))

def setup():
    R = root(); D = R/'Preprocessing'/'IEEE_CIS'; res = R/'Results'/'IEEE_CIS'
    O = res/NAME; O.mkdir(parents=True, exist_ok=True)
    protocol = joblib.load(D/'protocol.pkl')
    assert protocol['version']=='IEEE_CIS_FDB67_temporal_v1'
    assert protocol['n_trials']==N_TRIALS==20 and protocol['seeds']==SEEDS and protocol['n_splits']==3
    initial = reference(res)
    manifest = dict(version='catboost_full_ieee_followup_v1', name=NAME,
                    data={f:sha(D/f) for f in ('protocol.pkl','temporal_folds.pkl','data_no_smote.pkl')},
                    code=sha(Path(__file__)), legacy=sha(Path(legacy.__file__)),
                    versions={n:md.version(n) for n in ('catboost','optuna','scikit-learn','numpy','pandas','joblib')},
                    initial=initial, reference_sha=sha(res/'CatBoost_Balanced'/'best_config.pkl'),
                    seeds=SEEDS, trials=N_TRIALS, space=SPACE, max_iter=MAX_ITER,
                    patience=PATIENCE, period=PERIOD, threads=THREADS,
                    objective='mean_temporal_fold_average_precision', weights='Balanced')
    path=O/'run_manifest.pkl'
    if path.is_file():
        if joblib.load(path)!=manifest: raise RuntimeError('Manifeste incompatible. Ne pas écraser les résultats.')
    else:
        if any(O.iterdir()): raise RuntimeError('Résultats sans manifeste.')
        atomic_dump(manifest,path)
    return D,O,initial,digest(manifest)

def select_common_iteration(histories):
    common=sorted(set.intersection(*(set(h) for h in histories)))
    if not common: raise ValueError('Aucune itération commune aux folds.')
    scores=np.array([[h[i] for i in common] for h in histories], dtype=float)
    if not np.isfinite(scores).all(): raise FloatingPointError('AP non finie.')
    j=int(np.argmax(scores.mean(axis=0)))
    return int(common[j]), scores[:,j]

def run_training():
    from catboost import CatBoostClassifier
    res = root()/'Results'/'IEEE_CIS'
    with acquire_lock(res/'catboost_full_followup.lock'):
        D,O,initial,sig = setup()
        print(f'{NAME} | {N_TRIALS} essais | {MAX_ITER} arbres max | CPU {THREADS} threads',flush=True)
        print('Premier essai (ancienne configuration choisie sur CV, nouveau plafond) :',initial,flush=True)
        fs=load_folds(D)
        def evaluate(p,number):
            dest=O/'Trials'/digest(dict(p=p,signature=sig));dest.mkdir(parents=True,exist_ok=True)
            histories=[]; seconds=[]; trees=[]
            for f in fs:
                i=f['fold']; path=dest/f'fold_{i}.pkl'
                if path.is_file():
                    r=joblib.load(path)
                    assert r['p']==p and r['signature']==sig
                    print(f'Essai {number} | fold {i}/3 repris',flush=True)
                else:
                    start=time.perf_counter();print(f'Essai {number} | fold {i}/3',flush=True)
                    tr,ev=pools(f,'train'),pools(f,'eval')
                    model=CatBoostClassifier(**parameters(p,42,MAX_ITER))
                    model.fit(tr,eval_set=ev,use_best_model=False,early_stopping_rounds=PATIENCE,verbose=100)
                    y=np.asarray(f['y_eval'])
                    a={1:float(average_precision_score(y,model.predict_proba(ev,ntree_end=1,thread_count=THREADS)[:,1]))}
                    end=int(model.tree_count_//PERIOD*PERIOD)
                    if end>=PERIOD:
                        for j,pr in enumerate(model.staged_predict_proba(ev,ntree_end=end,eval_period=PERIOD,thread_count=THREADS),1):
                            a[j*PERIOD]=float(average_precision_score(y,pr[:,1]))
                    if not np.isfinite(list(a.values())).all(): raise FloatingPointError('AP non finie')
                    r=dict(p=p,signature=sig,ap=a,seconds=time.perf_counter()-start,trees=int(model.tree_count_))
                    atomic_dump(r,path);del tr,ev,model;gc.collect()
                histories.append(r['ap']);seconds.append(r['seconds']);trees.append(r['trees'])
                print(f"Fold {i} | AP max={max(r['ap'].values()):.6f} | arbres={r['trees']} | {r['seconds']:.1f}s",flush=True)
            it,ap=select_common_iteration(histories)
            return dict(params=p,iterations=it,mean_ap=float(ap.mean()),std_ap=float(ap.std(ddof=1)),
                        fold_ap=ap.tolist(),signature=sig,fold_seconds=seconds,fold_tree_counts=trees)
        cfg=trial_study(NAME,O,sig,suggest,evaluate,initial)
        del fs;gc.collect()
        base=load_base(D);tr=pools(base,'train');rows=[]
        for seed in SEEDS:
            path=O/f'catboost_seed_{seed}.cbm';meta=O/f'seed_{seed}_meta.pkl'
            if path.is_file() and meta.is_file():
                rec=joblib.load(meta)
                assert rec['signature']==sig and rec['config']==cfg and rec['checkpoint_sha']==sha(path)
            else:
                start=time.perf_counter();m=CatBoostClassifier(**parameters(cfg['params'],seed,cfg['iterations']))
                m.fit(tr,verbose=False)
                tmp=path.with_name(path.stem+'.tmp.cbm');m.save_model(str(tmp));os.replace(tmp,path)
                rec=dict(signature=sig,config=cfg,seed=seed,seconds=time.perf_counter()-start,
                         iterations=cfg['iterations'],checkpoint=path.name,checkpoint_sha=sha(path))
                atomic_dump(rec,meta);del m
            rows.append({k:v for k,v in rec.items() if k not in ('signature','config')})
            print(f'Graine {seed} sauvegardée | {rec["seconds"]:.1f}s',flush=True)
        del tr;gc.collect()
        ev=pools(base,'val')
        def predict(seed):
            m=CatBoostClassifier();m.load_model(str(O/f'catboost_seed_{seed}.cbm'))
            return m.predict_proba(ev,thread_count=THREADS)[:,1]
        evaluate_scores(O,NAME,base,cfg,predict,rows)
        history=[]
        for p in (O/'Trials').glob('*/fold_*.pkl'):
            r=joblib.load(p);assert r['signature']==sig
            history.append(dict(configuration=p.parent.name,fold=int(p.stem.split('_')[-1]),
                                seconds=r['seconds'],trees=r['trees']))
        atomic_csv(pd.DataFrame(history),O/'cv_fold_costs.csv')
        return cfg

def run_calibration():
    from ieee_cv_calibration import cat_prediction, calibrate, external_for, write_tables, valid_probs, EPS
    import ieee_cv_calibration as calmod
    res=root()/'Results'/'IEEE_CIS'
    with acquire_lock(res/'catboost_full_followup.lock'):
        D,O,_,sig=setup()
        cfg=joblib.load(O/'best_config.pkl');done=joblib.load(O/'completed.pkl')
        assert cfg==done['config'] and done['models']==len(SEEDS) and cfg['signature']==sig
        out=O/'Calibration_CV';out.mkdir(exist_ok=True)
        fs=load_folds(D);base=load_base(D)
        y=np.asarray(base['y_val'],dtype=np.int64);ids=np.asarray(base['val_ids'],dtype=np.int64);del base
        ycv=np.concatenate([np.asarray(f['y_eval'],dtype=np.int64) for f in fs])
        idx=np.concatenate([np.asarray(f['eval_indices'],dtype=np.int64) for f in fs])
        assert len(np.unique(idx))==len(idx)==len(ycv)
        external=external_for(O,NAME,ids,y)
        base_sig=dict(run=sig,config=cfg,cal_code=sha(Path(calmod.__file__)),raw_sha=sha(O/'validation_predictions.csv'))
        rows=[]
        for seed in SEEDS:
            csig=digest(dict(base_sig,seed=seed));dest=out/f'seed_{seed}';dest.mkdir(exist_ok=True)
            final=dest/'calibration.pkl'
            if final.is_file():
                rec=joblib.load(final);assert rec['signature']==csig and np.array_equal(rec['transaction_id'],ids) and np.array_equal(rec['y_true'],y)
                print(f'Calibration {seed} reprise',flush=True)
            else:
                parts=[]
                for f in fs:
                    i=f['fold'];p=dest/f'fold_{i}.pkl';fy=np.asarray(f['y_eval'],dtype=np.int64);fi=np.asarray(f['eval_indices'],dtype=np.int64)
                    if p.is_file():
                        cached=joblib.load(p)
                        assert cached['signature']==csig and np.array_equal(cached['indices'],fi) and np.array_equal(cached['y'],fy)
                    else:
                        print(f'Calibration {seed} | fold {i}/3',flush=True);start=time.perf_counter()
                        scores=valid_probs(cat_prediction(cfg,seed,f),len(fy))
                        cached=dict(signature=csig,indices=fi,y=fy,p=scores,seconds=time.perf_counter()-start)
                        atomic_dump(cached,p)
                    parts.append(valid_probs(cached['p'],len(fy)))
                cal,pcal,row=calibrate(np.concatenate(parts),ycv,external[seed],y)
                row.update(model=NAME,seed=seed)
                rec=dict(signature=csig,calibrator=cal,epsilon=EPS,calibration_source='temporal_cv_oof',
                         metrics=row,transaction_id=ids,y_true=y,proba_cal=pcal)
                atomic_dump(rec,final)
            rows.append(rec['metrics'])
            print(f'Calibration {seed} enregistrée',flush=True)
        cv=pd.DataFrame([dict(model=NAME,AP_CV=cfg['mean_ap'],std_CV=cfg['std_ap'])])
        s=write_tables(out,rows,cv)
        assert len(rows)==len(SEEDS)
        atomic_dump(dict(model=NAME,seeds=SEEDS,source='temporal_cv_oof',signature=digest(base_sig)),out/'completed.pkl')
        print('Calibration terminée. Test non chargé.',flush=True)
        return s
