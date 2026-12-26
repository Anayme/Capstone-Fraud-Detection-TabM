"""Analyse de sensibilité ULB Revised : CV stratifiée sur le développement uniquement."""
from pathlib import Path
import hashlib
import importlib.metadata as md
import time
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from ieee_common import atomic_dump, atomic_csv, atomic_torch, read_pt, digest, sha, SEEDS, THREADS
from ieee_common_v2 import get_device, free_memory, seed_all, loss_neural, cpu_state
from run_ieee_night import acquire_lock

TRAIN_END, DEV_END = 198607, 241165
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
N_FOLDS, SPLIT_SEED, BATCH = 5, 42, 1024
MODELS = ["LR_standard", "LR_balanced_audit", "CatBoost_Balanced", "V4", "V5",
          "TabM_PLE", "MLP", "V7", "V7_Ablation"]
NEURAL = set(MODELS) - {"LR_standard", "LR_balanced_audit", "CatBoost_Balanced"}


def project_root():
    for p in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents,
              Path(r"D:\5IIR\Projet capstone")]:
        if (p / "ULB" / "creditcard.csv").is_file() and (p/"Preprocessing"/"Revised"/"protocol.pkl").is_file():
            return p
    raise FileNotFoundError("Projet introuvable : ULB/creditcard.csv et Preprocessing/Revised/protocol.pkl requis.")


def load_development(root):
    protocol = joblib.load(root/"Preprocessing"/"Revised"/"protocol.pkl")
    if list(protocol["feature_names"]) != FEATURES or protocol["amount_policy"] != "log1p":
        raise ValueError("Protocole Revised incompatible.")
    # La source ULB est chronologique. Lecture du préfixe nécessaire uniquement ;
    # les lignes éventuellement lues en avance dans le dernier bloc sont écartées.
    chunks = []
    last = -np.inf
    count = 0
    for chunk in pd.read_csv(root/"ULB"/"creditcard.csv", chunksize=20000):
        t = chunk.Time.to_numpy()
        if not len(t):
            continue
        if t[0] < last or np.any(t[1:] < t[:-1]):
            raise ValueError("CSV non chronologique. Arrêt, aucune évaluation.")
        last = t[-1]
        chunks.append(chunk)
        count += len(chunk)
        if count >= DEV_END:
            df = pd.concat(chunks, ignore_index=True).drop_duplicates()
            if len(df) > DEV_END:
                if df.Time.iloc[DEV_END-1] >= df.Time.iloc[DEV_END]:
                    raise ValueError("Frontière chronologique incompatible.")
                df = df.iloc[:DEV_END].copy()
                break
    else:
        raise ValueError("Préfixe Revised incomplet.")
    if set(df.columns) != set(FEATURES+["Time","Class"]):
        raise ValueError("Colonnes inattendues.")
    if not np.isfinite(df.to_numpy()).all() or df.Amount.min() < 0 or set(df.Class.unique()) != {0,1}:
        raise ValueError("Données invalides.")
    y = df.Class.to_numpy(dtype=np.int64)
    if len(y) != DEV_END or int(y[:TRAIN_END].sum()) != 366 or int(y[TRAIN_END:].sum()) != 55:
        raise ValueError("Les effectifs ne reproduisent pas Revised. Ne pas modifier les limites.")
    if not df.Time.iloc[TRAIN_END-1] < df.Time.iloc[TRAIN_END]:
        raise ValueError("Frontière train/validation incompatible.")
    x = df[FEATURES].to_numpy(dtype=np.float64, copy=True)
    x[:, -1] = np.log1p(x[:, -1])
    return x, y


def configs(root):
    r = root/"Results"/"Revised"
    paths = {
        "LR_standard": r/"LogisticRegression"/"lr_standard_seed_42.pkl",
        "LR_balanced_audit": r/"LogisticRegression_Balanced_Audit"/"best_config.pkl",
        "CatBoost_Balanced": r/"CatBoost_Balanced"/"best_config.pkl",
        "V4": r/"TabM_Imbalance"/"V4"/"best_config.pkl",
        "V5": r/"TabM_Imbalance"/"V5"/"best_config.pkl",
        "TabM_PLE": r/"TabM_Embeddings"/"TabM_PLE"/"best_config.pkl",
        "MLP": r/"MLP"/"best_config.pkl",
        "V7": r/"Contribution"/"V7"/"best_config.pkl",
        "V7_Ablation": r/"Contribution"/"V7_Ablation"/"best_config.pkl",
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Configurations historiques manquantes :\n" + "\n".join(missing))
    result = {}
    for n,p in paths.items():
        c = joblib.load(p)
        if n == "LR_standard":
            pars = c.get_params(deep=False)
            assert pars["class_weight"] is None
            result[n] = dict(params=pars, source=str(p.relative_to(root)), file_hash=sha(p))
        else:
            pars = dict(c["params"])
            if n == "LR_balanced_audit":
                assert pars["class_weight"] == "balanced" and np.isclose(pars["C"],1e-5)
            if n == "TabM_PLE":
                pars["loss"] = "weighted"
            if n == "MLP":
                pars["loss"] = "bce"
            result[n] = dict(params=pars, source=str(p.relative_to(root)), file_hash=sha(p))
            if n in NEURAL:
                result[n]["epochs"] = int(c["epochs"])
                assert 1 <= result[n]["epochs"] <= 50
            elif n == "CatBoost_Balanced":
                result[n]["iterations"] = int(c["iterations"])
                assert result[n]["iterations"] > 0
        result[n]["smote"] = n == "MLP"
    assert result["V4"]["params"]["loss"] == "bce"
    assert result["V5"]["params"]["loss"] == "weighted"
    assert result["V7"]["params"]["loss"] == result["V7_Ablation"]["params"]["loss"] == "adaptive"
    assert result["V7_Ablation"]["params"] == dict(result["V7"]["params"], strength=0.)
    assert result["V7"]["epochs"] == result["V7_Ablation"]["epochs"]
    return result


def prepared_fold(x,y,tr,ev,smote):
    scale = StandardScaler().fit(x[tr])
    a, b = scale.transform(x[tr]), scale.transform(x[ev])
    t = y[tr]
    if smote:
        from imblearn.over_sampling import BorderlineSMOTE
        a,t = BorderlineSMOTE(sampling_strategy=.53846, kind="borderline-1",
               k_neighbors=5, m_neighbors=10, random_state=42).fit_resample(a,t)
        assert abs(t.mean()-.35)<.001
    return a,t,b


def classical(name,cfg,a,t,b,seed):
    p = dict(cfg["params"])
    if name.startswith("LR_"):
        from sklearn.linear_model import LogisticRegression
        p["random_state"] = int(seed)
        model = LogisticRegression(**p)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model.fit(a,t)
    else:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(**p, iterations=cfg["iterations"], random_seed=int(seed),
                loss_function="Logloss", eval_metric="PRAUC:type=Classic;use_weights=False",
                auto_class_weights="Balanced", task_type="CPU", thread_count=THREADS,
                verbose=False, allow_writing_files=False)
        model.fit(a,t)
    return model.predict_proba(b)[:,1]


def make_model(name,p,x,device):
    import torch
    from torch import nn
    if name == "MLP":
        layers=[]; width=x.shape[1]
        for _ in range(p["n_blocks"]):
            layers.extend([nn.Linear(width,p["width"]),nn.ReLU(),nn.Dropout(p["dropout"])])
            width=p["width"]
        return nn.Sequential(*layers,nn.Linear(width,1)).to(device)
    from tabm import TabM
    kw = {}
    if name == "TabM_PLE":
        from rtdl_num_embeddings import compute_bins, PiecewiseLinearEmbeddings
        bins=compute_bins(x,n_bins=int(p["n_bins"]))
        assert len(bins)==x.shape[1] and all(len(q)>=2 for q in bins)
        kw["num_embeddings"]=PiecewiseLinearEmbeddings(bins,p["d_embedding"],activation=False,version="B")
    return TabM.make(n_num_features=x.shape[1],cat_cardinalities=[],d_out=1,k=p["k"],
                     n_blocks=p["n_blocks"],d_block=p["d_block"],dropout=p["dropout"],
                     arch_type="tabm",**kw).to(device)


def neural(name,cfg,a,t,b,seed,device,progress,sig):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    p=cfg["params"]; epochs=cfg["epochs"]
    seed_all(seed,device)
    x=torch.as_tensor(a,dtype=torch.float32)
    y=torch.as_tensor(t,dtype=torch.float32).reshape(-1,1)
    model=make_model(name,p,x,device)
    opt=torch.optim.AdamW(model.parameters(),lr=p["lr"],weight_decay=p["wd"])
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(x,y),batch_size=BATCH,shuffle=True,generator=gen)
    start=0
    elapsed=0.
    if progress.exists():
        ck=read_pt(progress)
        assert ck["signature"]==sig
        start=int(ck["epoch"])
        assert 0 <= start <= epochs
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"]); torch.set_rng_state(ck["torch_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        elapsed=float(ck["seconds"])
        print(f"Reprise : {start}/{epochs} époques",flush=True)
        del ck
    t0=time.perf_counter()
    for epoch in range(start+1,epochs+1):
        model.train()
        for xx,yy in loader:
            xx,yy=xx.to(device),yy.to(device)
            opt.zero_grad(set_to_none=True)
            if name=="MLP":
                loss=F.binary_cross_entropy_with_logits(model(xx),yy)
            else:
                loss=loss_neural(model(x_num=xx),yy,p)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Loss non finie")
            loss.backward();opt.step()
        if device.type=="cuda": torch.cuda.synchronize(device)
        atomic_torch(dict(signature=sig,epoch=epoch,model=cpu_state(model),
                  optimizer=opt.state_dict(),generator=gen.get_state(),torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None,
                  seconds=elapsed+time.perf_counter()-t0),progress)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f"{name} | époque {epoch}/{epochs}",flush=True)
    model.eval();scores=[]
    with torch.inference_mode():
        for xx in torch.as_tensor(b,dtype=torch.float32).split(BATCH):
            xx=xx.to(device)
            if name=="MLP":
                scores.append(model(xx).sigmoid().reshape(-1).cpu())
            else:
                scores.append(model(x_num=xx).sigmoid().mean(dim=1).reshape(-1).cpu())
    return torch.cat(scores).numpy()


def score(y,p):
    return dict(AP=float(average_precision_score(y,p)), ROC_AUC=float(roc_auc_score(y,p)),
                Brier_raw=float(brier_score_loss(y,p)), LogLoss_raw=float(log_loss(y,p,labels=[0,1])),
                Brier_fraud_raw=float(np.mean((1-p[y==1])**2)))


def table_update(out,y,splits,config,sig):
    folds=[]; seeds=[]; summary=[]
    for name in MODELS:
        rows=pd.DataFrame({"dev_row":np.arange(len(y)),"y_true":y})
        fold_id=np.zeros(len(y),dtype=int)
        for i,(_,ev) in enumerate(splits,1):
            fold_id[ev]=i
        rows["fold"]=fold_id
        for seed in SEEDS:
            arr=np.full(len(y),np.nan)
            fap=[]
            for i,(_,ev) in enumerate(splits,1):
                f=out/name/f"seed_{seed}"/f"fold_{i}.pkl"
                if not f.exists(): continue
                obj=joblib.load(f)
                assert obj["signature"]==digest([sig,name,seed,i])
                assert np.array_equal(obj["indices"],ev)
                q=obj["proba"]
                arr[ev]=q
                met=score(y[ev],q); fap.append(met["AP"])
                folds.append(dict(model=name,seed=seed,fold=i,n=len(ev),frauds=int(y[ev].sum()),**met))
            if np.isfinite(arr).all():
                rows[f"seed_{seed}"]=arr
                seeds.append(dict(model=name,seed=seed,AP_fold_mean=float(np.mean(fap)),
                                  AP_fold_std=float(np.std(fap,ddof=1)),**score(y,arr)))
        completed=sum(r["model"]==name for r in seeds)
        if completed:
            atomic_csv(rows,out/name/"oof_predictions.csv")
            met=pd.DataFrame([r for r in seeds if r["model"]==name])
            summary.append(dict(model=name,seeds_completed=completed,n_folds=N_FOLDS,
                                AP_OOF_mean=met.AP.mean(),AP_OOF_std_seed=met.AP.std(ddof=1),
                                AP_fold_mean=met.AP_fold_mean.mean(),ROC_AUC_mean=met.ROC_AUC.mean(),
                                Brier_raw_mean=met.Brier_raw.mean(),LogLoss_raw_mean=met.LogLoss_raw.mean(),
                                Brier_fraud_raw_mean=met.Brier_fraud_raw.mean()))
    if folds: atomic_csv(pd.DataFrame(folds),out/"fold_metrics.csv")
    if seeds: atomic_csv(pd.DataFrame(seeds),out/"metrics_by_seed.csv")
    if summary:
        s=pd.DataFrame(summary).sort_values("AP_OOF_mean",ascending=False)
        atomic_csv(s,out/"comparison_summary.csv")
        return s
    return pd.DataFrame()


def run(device=None):
    import torch
    from importlib.util import find_spec
    missing=[n for n in ("imblearn","catboost","tabm","rtdl_num_embeddings") if find_spec(n) is None]
    if missing: raise ImportError(f"Paquets absents de l'environnement : {missing}")
    device=get_device(device)
    torch.set_num_threads(THREADS)
    root=project_root(); out=root/"Results"/"Revised"/"Stratified_CV"
    out.mkdir(parents=True,exist_ok=True)
    lock=acquire_lock(out/"run.lock")
    try:
        x,y=load_development(root)
        config=configs(root)
        splits=list(StratifiedKFold(n_splits=N_FOLDS,shuffle=True,random_state=SPLIT_SEED).split(x,y))
        assert np.array_equal(np.sort(np.concatenate([ev for _,ev in splits])),np.arange(len(y)))
        for tr,ev in splits: assert not np.intersect1d(tr,ev).size
        h=hashlib.sha256();h.update(x.tobytes());h.update(y.tobytes())
        manifest=dict(version="ulb_stratified_fixed_v1",data_hash=h.hexdigest(),configs=config,
                code_hash=sha(Path(__file__)),dependencies={n:md.version(n) for n in
                    ["numpy","pandas","scikit-learn","imbalanced-learn","torch","tabm","rtdl-num-embeddings","catboost"]},
                device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                split_seed=SPLIT_SEED,n_folds=N_FOLDS,seeds=SEEDS,batch=BATCH,
                train_end=TRAIN_END,dev_end=DEV_END)
        path=out/"run_manifest.pkl"
        if path.exists():
            if digest(joblib.load(path))!=digest(manifest):
                raise RuntimeError("Manifeste différent : ne pas mélanger les expériences. Conserver l'ancien dossier.")
        else:
            if any(p.name!="run.lock" for p in out.iterdir()):
                raise RuntimeError("Résultats existants sans manifeste.")
            atomic_dump(manifest,path)
        sig=digest(manifest)
        print(f"Développement : {len(y)} transactions, {y.sum()} fraudes | device={device}",flush=True)
        print("Test final exclu ; hyperparamètres et durées historiques fixés.",flush=True)
        print(pd.DataFrame([dict(model=n,epochs=c.get("epochs"),iterations=c.get("iterations"),
                   SMOTE=c["smote"],params=str(c["params"])) for n,c in config.items()]).to_string(index=False))
        for i,(tr,ev) in enumerate(splits,1):
            print(f"Fold {i}: train={len(tr)}, fraudes={sum(y[tr])}, eval={len(ev)}, fraudes={sum(y[ev])}",flush=True)
        total=len(MODELS)*len(SEEDS)*N_FOLDS
        done=0
        with threadpool_limits(limits=THREADS):
            for name in MODELS:
                cfg=config[name]
                for seed in SEEDS:
                    for i,(tr,ev) in enumerate(splits,1):
                        folder=out/name/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
                        f=folder/f"fold_{i}.pkl"; progress=folder/f"fold_{i}_progress.pt"
                        fsig=digest([sig,name,seed,i])
                        if f.exists():
                            old=joblib.load(f)
                            assert old["signature"]==fsig and np.array_equal(old["indices"],ev)
                            p=old["proba"]
                            if progress.exists(): progress.unlink()
                        else:
                            print(f"{name} | graine {seed} | fold {i}/{N_FOLDS}",flush=True)
                            a,t,b=prepared_fold(x,y,tr,ev,cfg["smote"])
                            t0=time.perf_counter()
                            if name in NEURAL:
                                p=neural(name,cfg,a,t,b,seed,device,progress,fsig)
                            else:
                                p=classical(name,cfg,a,t,b,seed)
                            p=np.asarray(p,dtype=np.float64).reshape(-1)
                            if p.shape!=ev.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
                                raise ValueError("Prédictions invalides.")
                            atomic_dump(dict(signature=fsig,indices=ev,proba=p,seconds=time.perf_counter()-t0),f)
                            if progress.exists(): progress.unlink()
                            del a,t,b
                            free_memory(device)
                        done+=1
                        print(f"{done}/{total} folds | {name} | seed={seed} | fold={i} | AP={average_precision_score(y[ev],p):.6f}",flush=True)
                    table_update(out,y,splits,config,sig)
        s=table_update(out,y,splits,config,sig)
        assert len(s)==len(MODELS) and (s.seeds_completed==len(SEEDS)).all()
        atomic_dump(dict(signature=sig,models=MODELS,folds=total),out/"completed.pkl")
        print("Terminé : ",out,flush=True)
        return s
    finally:
        lock.close()
