"""Calibration Platt sur les predictions hors apprentissage des folds temporels.
Reutilise les configurations deja choisies et les predictions externes sauvegardees.
Aucun acces au test final et aucune nouvelle optimisation.
"""
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
import ieee_common_v2 as common
from ieee_common import (root, load_folds, load_base, cat_frame, digest, sha,
                         atomic_dump, atomic_csv, SEEDS, THREADS)
from run_ieee_night import acquire_lock

MODELS = ["TabM_PLE_Full", "CatBoost_Balanced", "TabM_PLE", "TabM_Periodic",
          "MLP_weighted", "LR_standard", "LR_balanced", "TabM_V4", "TabM_V5",
          "TabM_V6", "TabM_V7", "TabM_V7_Ablation", "TabM_V3"]
EPS = 1e-7

def source_folder(res, name):
    return res / ("LogisticRegression" if name.startswith("LR_") else name)

def config_for(folder, name):
    if not (folder / "comparison_summary.csv").is_file():
        raise FileNotFoundError(f"Experience non terminee : {name}")
    cfg = joblib.load(folder / "best_config.pkl")
    if name.startswith("LR_"):
        return cfg[name]
    done = joblib.load(folder / "completed.pkl")
    if done["config"] != cfg or done["models"] != len(SEEDS):
        raise RuntimeError(f"Configuration ou nombre de graines incompatible : {name}")
    return cfg

def make_design(d, part):
    # Meme design creux que 00_logreg_ieee_cis : six categories et indicateurs.
    x = np.asarray(d[f"X_{part}"])
    c = np.asarray(d[f"X_{part}_cat"])
    cards = np.asarray(d["cat_cardinalities"], dtype=np.int64)
    assert len(x) == len(c) and c.shape[1] == len(cards)
    assert (c >= 0).all() and (c < cards[None,:]).all()
    assert (cards[6:] == 2).all() and np.isfinite(x).all()
    offsets = np.r_[0, np.cumsum(cards[:5])]
    cols = (c[:,:6].astype(np.int64) + offsets[None,:]).ravel()
    row = np.repeat(np.arange(len(c), dtype=np.int32), 6)
    hot = sparse.csr_matrix((np.ones(len(cols), dtype=np.float64), (row,cols)),
                            shape=(len(c), int(cards[:6].sum())))
    return sparse.hstack([sparse.csr_matrix(x, dtype=np.float64), hot,
                          sparse.csr_matrix(c[:,6:], dtype=np.float64)], format="csr")

def lr_prediction(cfg, seed, fold):
    x, xv = make_design(fold, "train"), make_design(fold, "eval")
    for it in (1000, 3000):
        m = LogisticRegression(C=float(cfg["C"]), class_weight=cfg["class_weight"],
                               solver="lbfgs", max_iter=it, tol=1e-4, random_state=seed)
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=THREADS):
            warnings.simplefilter("always", ConvergenceWarning)
            m.fit(x, fold["y_train"])
            if not any(issubclass(w.category, ConvergenceWarning) for w in caught):
                return m.predict_proba(xv)[:,1]
    raise RuntimeError("Regression logistique non convergee.")

def cat_prediction(cfg, seed, fold):
    from catboost import CatBoostClassifier, Pool
    cats = fold["feature_names_cat"][:6]
    tr = Pool(cat_frame(fold, "train"), label=fold["y_train"], cat_features=cats)
    ev = Pool(cat_frame(fold, "eval"), cat_features=cats)
    model = CatBoostClassifier(**cfg["params"], iterations=int(cfg["iterations"]),
        loss_function="Logloss", eval_metric="PRAUC:type=Classic;use_weights=False",
        auto_class_weights="Balanced", task_type="CPU", thread_count=THREADS,
        random_seed=seed, verbose=False, allow_writing_files=False,
        bootstrap_type="Bayesian")
    model.fit(tr, verbose=False)
    return model.predict_proba(ev, thread_count=THREADS)[:,1]

def valid_probs(p, n):
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if len(p) != n or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Predictions invalides.")
    return p

def fold_prediction(name, cfg, seed, fold, folder, sig, device):
    i = fold["fold"]
    path = folder / f"fold_{i}.pkl"
    progress = folder / f"fold_{i}_progress.pt"
    y = np.asarray(fold["y_eval"], dtype=np.int64)
    idx = np.asarray(fold["eval_indices"], dtype=np.int64)
    if path.is_file():
        obj = joblib.load(path)
        assert obj["signature"] == sig
        assert np.array_equal(obj["indices"], idx) and np.array_equal(obj["y"], y)
        print(f"{name} | seed {seed} | fold {i} repris", flush=True)
        return valid_probs(obj["p"], len(y))
    print(f"{name} | seed {seed} | fold {i}/3", flush=True)
    t = time.perf_counter()
    if name.startswith("LR_"):
        p = lr_prediction(cfg, seed, fold)
    elif name == "CatBoost_Balanced":
        p = cat_prediction(cfg, seed, fold)
    else:
        # Epoque fixee par la recherche deja terminee ; pas d'evaluation
        # intermediaire, pas de nouvel arret anticipe, pas de nouvel Optuna.
        m, bins, _, _, _ = common.fit_neural(name, cfg["params"], fold, seed,
            int(cfg["epochs"]), progress, sig, eval_part=None, device=device)
        p = common.neural_predict(m, common.tensors(fold, "eval"))
        del m, bins
        common.free_memory(device)
    p = valid_probs(p, len(y))
    atomic_dump(dict(signature=sig, indices=idx, y=y, p=p,
                     seconds=time.perf_counter()-t), path)
    if progress.exists():
        progress.unlink()
    print(f"Fold {i} sauvegarde | AP={average_precision_score(y,p):.6f}", flush=True)
    return p

def external_for(folder, name, ids, y):
    df = pd.read_csv(folder / "validation_predictions.csv")
    df = df.loc[df.model.eq(name)]
    if df.groupby("seed").size().to_dict() != {s:len(ids) for s in SEEDS}:
        raise ValueError(f"Graines ou effectifs externes incompatibles : {name}")
    pred = {}
    for seed in SEEDS:
        q = df.loc[df.seed.eq(seed)].set_index("transaction_id", verify_integrity=True)
        q = q.loc[ids]
        assert np.array_equal(q.y_true.to_numpy(), y)
        pred[seed] = valid_probs(q.proba.to_numpy(), len(ids))
    return pred

def calibrate(pcv, ycv, pe, ye):
    # Fit exclusivement sur les scores des folds internes.
    x = logit(np.clip(pcv, EPS, 1-EPS)).reshape(-1,1)
    xe = logit(np.clip(pe, EPS, 1-EPS)).reshape(-1,1)
    with threadpool_limits(limits=THREADS):
        cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(x, ycv)
        pcal = cal.predict_proba(xe)[:,1]
    pcal = valid_probs(pcal, len(ye))
    row = dict(AP_raw=average_precision_score(ye,pe),
               AP_cal=average_precision_score(ye,pcal),
               ROC_AUC_raw=roc_auc_score(ye,pe), ROC_AUC_cal=roc_auc_score(ye,pcal),
               Brier_raw=brier_score_loss(ye,pe), Brier_cal=brier_score_loss(ye,pcal),
               LogLoss_raw=log_loss(ye,pe,labels=[0,1]),
               LogLoss_cal=log_loss(ye,pcal,labels=[0,1]),
               Brier_fraud_raw=float(np.mean((1-pe[ye==1])**2)),
               Brier_fraud_cal=float(np.mean((1-pcal[ye==1])**2)),
               platt_slope=float(cal.coef_[0,0]), cv_rows=len(ycv), cv_frauds=int(ycv.sum()))
    return cal, pcal, row

def write_tables(out, rows, cv):
    m = pd.DataFrame(rows)
    atomic_csv(m, out / "metrics_by_seed.csv")
    keys = [c for c in m.columns if c not in ("model","seed","cv_rows","cv_frauds")]
    agg = m.groupby("model")[keys].agg(["mean","std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    n = m.groupby("model").size().rename("seeds_completed")
    s = agg.join(n).reset_index().merge(cv, on="model", validate="one_to_one")
    s = s.sort_values("AP_CV", ascending=False)
    atomic_csv(s, out / "global_summary.csv")
    return s

def run_cv_calibration(device=None):
    import torch
    device = common.get_device(device)
    torch.set_num_threads(THREADS)
    R = root()
    D = R / "Preprocessing" / "IEEE_CIS"
    RES = R / "Results" / "IEEE_CIS"
    OUT = RES / "Calibration_CV"
    OUT.mkdir(parents=True, exist_ok=True)
    with acquire_lock(OUT / "calibration.lock"):
        # Refuser de demarrer sur des experiences non terminees.
        configs = {n:config_for(source_folder(RES,n),n) for n in MODELS}
        fs = load_folds(D)
        base = load_base(D)
        ids = np.asarray(base["val_ids"], dtype=np.int64)
        y = np.asarray(base["y_val"], dtype=np.int64)
        del base
        assert ids.size == np.unique(ids).size == len(y)
        cv_y = np.concatenate([np.asarray(f["y_eval"], dtype=np.int64) for f in fs])
        cv_idx = np.concatenate([np.asarray(f["eval_indices"], dtype=np.int64) for f in fs])
        assert len(cv_idx) == len(np.unique(cv_idx)) == len(cv_y)
        assert np.unique(cv_y).size == 2 and np.unique(y).size == 2
        print("CV calibration :", len(cv_y), "transactions /", int(cv_y.sum()), "fraudes",
              "| externe :",len(y), "/",int(y.sum()),"|",device,flush=True)
        data_hash = {f:sha(D/f) for f in ("protocol.pkl","temporal_folds.pkl","data_no_smote.pkl")}
        code_hash = {Path(p).name:sha(Path(p)) for p in (__file__,common.__file__,common.legacy.__file__)}
        cv = pd.DataFrame([dict(model=n,AP_CV=float(configs[n]["mean_ap"]),
                                std_CV=float(configs[n]["std_ap"])) for n in MODELS])
        rows = []
        for name in MODELS:
            cfg = configs[name]
            folder = source_folder(RES,name)
            external = external_for(folder,name,ids,y)
            base_sig = dict(version="cv_platt_v1", model=name, config=cfg,
                            data=data_hash, code=code_hash, device=str(device),
                            raw_hash=sha(folder/"validation_predictions.csv"))
            for seed in SEEDS:
                sig = digest(dict(base_sig, seed=seed))
                dest = OUT / name / f"seed_{seed}"
                dest.mkdir(parents=True, exist_ok=True)
                final = dest / "calibration.pkl"
                if final.exists():
                    rec = joblib.load(final)
                    if rec["signature"] != sig:
                        raise RuntimeError(f"Signature differente : {final}")
                    print(f"{name} seed {seed} : calibration reprise", flush=True)
                else:
                    p_cv = np.concatenate([fold_prediction(name,cfg,seed,f,dest,sig,device) for f in fs])
                    cal, pcal, row = calibrate(p_cv,cv_y,external[seed],y)
                    row.update(model=name, seed=seed)
                    rec = dict(signature=sig, calibrator=cal, epsilon=EPS,
                               calibration_source="temporal_cv_oof", metrics=row,
                               transaction_id=ids, y_true=y, proba_cal=pcal)
                    atomic_dump(rec,final)
                    print(f"{name} seed {seed} | Brier {row['Brier_raw']:.6f} -> {row['Brier_cal']:.6f}",flush=True)
                rows.append(rec["metrics"])
                s = write_tables(OUT,rows,cv)
            print(f"{name} : cinq calibrations terminees",flush=True)
        assert len(rows) == len(MODELS)*len(SEEDS)
        atomic_dump(dict(models=MODELS,seeds=SEEDS,source="temporal_cv_oof"),
                    OUT/"completed.pkl")
        print("Calibration CV terminee. Aucun acces au test final.",flush=True)
        return s
