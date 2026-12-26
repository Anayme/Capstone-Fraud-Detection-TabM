"""Calibration Platt ULB Revised sur les scores OOF temporels (3 folds).
Les configurations historiques sont figées. Le test final est exclu.
Utilise les modules existants, sans modifier leurs fichiers ni résultats.
"""
from pathlib import Path
import time
import warnings
import importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import ieee_common as legacy
import ieee_common_v2 as common
import ieee_cv_calibration as calibration
import ulb_stratified as ulb
import bootstrap_ap as bootstrap
from ieee_common import atomic_dump, atomic_csv, atomic_torch, read_pt, digest, sha, SEEDS, THREADS
from run_ieee_night import acquire_lock

# Les 17 configurations Revised présentes dans le bootstrap externe.
MODELS = ["LR_standard","LR_balanced","LR_balanced_audit","CatBoost_Balanced","CatBoost",
          "TabM_PLE","V5","V4","TabM_Periodic","V6","V7","V7_Ablation",
          "V3","V2","V1","SMOTE_control","MLP"]
CLASSICAL = {"LR_standard","LR_balanced","LR_balanced_audit","CatBoost_Balanced","CatBoost"}
SMOTE = {"V1","V2","SMOTE_control","CatBoost","MLP"}
LOSSES = dict(V1="bce", V2="bce", V3="bce", V4="bce", V5="weighted",
              V6="focal", V7="adaptive", V7_Ablation="adaptive", SMOTE_control="bce",
              MLP="bce", TabM_PLE="weighted", TabM_Periodic="weighted")
BATCH = 1024
EXPECTED_FOLDS = [(49652,49653,148,75),(99305,49651,223,56),(148956,49651,279,87)]


def configs(root):
    r=root/"Results"/"Revised"
    paths={n:r/"TabM_Imbalance"/n/"best_config.pkl" for n in ("V3","V4","V5","V6","SMOTE_control")}
    paths.update({n:r/"TabM_V1_V2"/n/"best_config.pkl" for n in ("V1","V2")})
    paths.update({n:r/"Contribution"/n/"best_config.pkl" for n in ("V7","V7_Ablation")})
    paths.update({n:r/"TabM_Embeddings"/n/"best_config.pkl" for n in ("TabM_PLE","TabM_Periodic")})
    paths.update({n:r/n/"best_config.pkl" for n in ("MLP","CatBoost","CatBoost_Balanced")})
    paths["LR_balanced_audit"]=r/"LogisticRegression_Balanced_Audit"/"best_config.pkl"
    for n in ("LR_standard","LR_balanced"):
        paths[n]=r/"LogisticRegression"/"best_configs.csv"
    missing=sorted({str(p) for p in paths.values() if not p.is_file()})
    if missing: raise FileNotFoundError("Configurations manquantes :\n"+"\n".join(missing))
    result={}
    for name in MODELS:
        p=paths[name]
        if name in ("LR_standard","LR_balanced"):
            tab=pd.read_csv(p)
            rows=tab[tab.model.eq(name.removeprefix("LR_"))]
            if len(rows)!=1: raise ValueError(f"Ligne LR historique introuvable : {name}")
            c=rows.iloc[0].to_dict()
            params=dict(C=float(c["C"]),class_weight=None if name=="LR_standard" else "balanced",
                        solver="lbfgs",max_iter=2000,tol=1e-4)
        else:
            c=joblib.load(p)
            params=dict(c["params"])
        cfg=dict(params=params,mean_ap=float(c["mean_ap"]),std_ap=float(c["std_ap"]),
                 smote=name in SMOTE,source=str(p.relative_to(root)),source_sha=sha(p))
        if name not in CLASSICAL:
            expected=LOSSES[name]
            if params.get("loss",expected)!=expected:
                raise ValueError(f"Loss historique incompatible : {name}")
            params["loss"]=expected
            cfg["epochs"]=int(c["epochs"])
            assert 1<=cfg["epochs"]<=50
        elif name.startswith("CatBoost"):
            cfg["iterations"]=int(c["iterations"])
            assert cfg["iterations"]>0
        result[name]=cfg
    a,b=result["V7"],result["V7_Ablation"]
    assert b["params"]==dict(a["params"],strength=0.) and b["epochs"]==a["epochs"]
    assert result["LR_balanced_audit"]["params"]["class_weight"]=="balanced"
    return result


def folds_for(root,labels):
    p=root/"Preprocessing"/"Revised"/"temporal_folds.pkl"
    fs=joblib.load(p)
    if isinstance(fs,dict): fs=list(fs.values())
    assert len(fs)==3
    for i,(f,expected) in enumerate(zip(fs,EXPECTED_FOLDS),1):
        tr=np.asarray(f["train_indices"],dtype=np.int64)
        ev=np.asarray(f["eval_indices"],dtype=np.int64)
        y=np.asarray(f["y_train"]).reshape(-1)
        ye=np.asarray(f["y_eval"]).reshape(-1)
        assert (len(tr),len(ev),int(y.sum()),int(ye.sum()))==expected, f"Fold {i}"
        assert np.array_equal(tr,np.arange(len(tr)))
        assert np.array_equal(ev,np.arange(len(tr),len(tr)+len(ev)))
        assert ev[-1]<ulb.TRAIN_END
        assert np.array_equal(labels[tr],y) and np.array_equal(labels[ev],ye)
        for a,t in [(f["X_train"],y),(f["X_eval"],ye),(f["X_train_smote"],f["y_train_smote"])]:
            a=np.asarray(a); t=np.asarray(t).reshape(-1)
            assert a.shape==(len(t),29) and np.isfinite(a).all() and np.isin(t,[0,1]).all()
        assert abs(np.mean(f["y_train_smote"])-.35)<.001
        print(f"Fold {i}: train={len(tr)} ({y.sum()} fraudes), eval={len(ev)} ({ye.sum()} fraudes)",flush=True)
    idx=np.concatenate([np.asarray(f["eval_indices"]) for f in fs])
    assert np.array_equal(idx,np.arange(EXPECTED_FOLDS[0][0],ulb.TRAIN_END))
    return fs


def fit_classical(name,cfg,x,y,xe,seed):
    if name != "CatBoost":
        if name=="CatBoost_Balanced":
            x,xe=np.asarray(x,dtype=np.float32),np.asarray(xe,dtype=np.float32)
        return ulb.classical(name,cfg,x,y,xe,seed)
    from catboost import CatBoostClassifier
    m=CatBoostClassifier(**cfg["params"],iterations=cfg["iterations"],random_seed=seed,
                   loss_function="Logloss",task_type="CPU",thread_count=THREADS,
                   verbose=False,allow_writing_files=False)
    m.fit(np.asarray(x,dtype=np.float32),y)
    return m.predict_proba(np.asarray(xe,dtype=np.float32))[:,1]


def make_model(name,p,x,device):
    if name!="TabM_Periodic":
        return ulb.make_model(name,p,x,device)
    from tabm import TabM
    from rtdl_num_embeddings import PeriodicEmbeddings
    emb=PeriodicEmbeddings(x.shape[1],p["d_embedding"],n_frequencies=p["n_frequencies"],
                          frequency_init_scale=p["frequency_init_scale"],activation=True,lite=True)
    return TabM.make(n_num_features=x.shape[1],cat_cardinalities=[],d_out=1,k=p["k"],
                     n_blocks=p["n_blocks"],d_block=p["d_block"],dropout=p["dropout"],
                     arch_type="tabm",num_embeddings=emb).to(device)


def loss(name,logits,y,p):
    import torch
    import torch.nn.functional as F
    if name=="MLP":
        return F.binary_cross_entropy_with_logits(logits,y)
    if name!="V6":
        return common.loss_neural(logits,y,p)
    # Formule Focal historique ULB : epsilon seulement si 0 < gamma < 1.
    target=y.unsqueeze(1).expand_as(logits)
    ce=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    modulator=1-torch.exp(-ce)
    if 0<p["gamma"]<1:
        modulator=modulator.clamp_min(torch.finfo(ce.dtype).eps)
    alpha=torch.where(target==1,p["alpha"],1-p["alpha"])
    return (alpha*modulator.pow(p["gamma"])*ce).mean()


def fit_neural(name,cfg,x,y,xe,seed,device,progress,sig):
    # Même architecture/optimiseur/batch que les notebooks Revised.
    # Un seul entraîneur pour toutes les variantes; aucune évaluation
    # intermédiaire, aucun Optuna ou nouvel arrêt selon le fold externe.
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    common.seed_all(seed,device)
    p=cfg["params"]; epochs=cfg["epochs"]
    x=torch.as_tensor(np.asarray(x),dtype=torch.float32)
    y=torch.as_tensor(np.asarray(y),dtype=torch.float32).reshape(-1,1)
    model=make_model(name,p,x,device)
    opt=torch.optim.AdamW(model.parameters(),lr=p["lr"],weight_decay=p["wd"])
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(x,y),batch_size=BATCH,shuffle=True,generator=gen,num_workers=0)
    start=0; elapsed=0.
    if progress.exists():
        ck=read_pt(progress)
        assert ck["signature"]==sig
        start=int(ck["epoch"]); assert 0<=start<=epochs
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"]);torch.set_rng_state(ck["torch_rng"])
        if device.type=="cuda": torch.cuda.set_rng_state_all(ck["cuda_rng"])
        elapsed=float(ck["seconds"]);del ck
        print(f"Reprise époque {start}/{epochs}",flush=True)
    t0=time.perf_counter()
    for epoch in range(start+1,epochs+1):
        model.train()
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            opt.zero_grad(set_to_none=True)
            z=model(xb) if name=="MLP" else model(x_num=xb)
            v=loss(name,z,yb,p)
            if not torch.isfinite(v).item(): raise FloatingPointError("Loss non finie.")
            v.backward();opt.step()
        if device.type=="cuda":torch.cuda.synchronize(device)
        atomic_torch(dict(signature=sig,epoch=epoch,model=common.cpu_state(model),
                    optimizer=opt.state_dict(),generator=gen.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None,
                    seconds=elapsed+time.perf_counter()-t0),progress)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f"{name} | époque {epoch}/{epochs}",flush=True)
    model.eval();scores=[]
    with torch.inference_mode():
        for xb in torch.as_tensor(np.asarray(xe),dtype=torch.float32).split(4096 if name=="MLP" else BATCH):
            xb=xb.to(device)
            q=model(xb).sigmoid() if name=="MLP" else model(x_num=xb).sigmoid().mean(dim=1)
            scores.append(q.reshape(-1).cpu())
    return torch.cat(scores).numpy()


def fold_prediction(name,cfg,seed,f,i,dest,sig,device):
    path=dest/f"fold_{i}.pkl";progress=dest/f"fold_{i}_progress.pt"
    fsig=digest([sig,i])
    idx=np.asarray(f["eval_indices"],dtype=np.int64)
    y=np.asarray(f["y_eval"],dtype=np.int64).reshape(-1)
    if path.exists():
        rec=joblib.load(path)
        assert rec["signature"]==fsig and np.array_equal(rec["indices"],idx) and np.array_equal(rec["y"],y)
        if progress.exists():progress.unlink()
        return calibration.valid_probs(rec["p"],len(y))
    print(f"{name} | graine {seed} | fold {i}/3",flush=True)
    x=f["X_train_smote"] if cfg["smote"] else f["X_train"]
    t=np.asarray(f["y_train_smote"] if cfg["smote"] else f["y_train"]).reshape(-1)
    xe=f["X_eval"];t0=time.perf_counter()
    if name in CLASSICAL:
        p=fit_classical(name,cfg,x,t,xe,seed)
    else:
        p=fit_neural(name,cfg,x,t,xe,seed,device,progress,fsig)
        common.free_memory(device)
    p=calibration.valid_probs(p,len(y))
    atomic_dump(dict(signature=fsig,indices=idx,y=y,p=p,
                 seconds=time.perf_counter()-t0,AP=float(average_precision_score(y,p))),path)
    if progress.exists():progress.unlink()
    return p


def calibrate_external(pcv,ycv,pe,y):
    # Paramètres identiques à IEEE-CIS. Les labels externes sont uniquement
    # utilisés pour les métriques, jamais pour fit() ni le choix du calibrateur.
    with warnings.catch_warnings():
        warnings.filterwarnings("error",category=ConvergenceWarning)
        fitted,pcal,metrics=calibration.calibrate(pcv,ycv,pe,y)
    metrics["platt_intercept"]=float(fitted.intercept_[0])
    metrics["AP_CV_refit_OOF"]=float(average_precision_score(ycv,pcv))
    return fitted,pcal,metrics


def write_predictions(out,name,records,y):
    data=pd.DataFrame({"row":np.arange(len(y)), "y":y})
    for seed,rec in records.items():
        data[f"raw__{seed}"]=rec["proba_raw"]
        data[f"cal__{seed}"]=rec["proba_cal"]
    atomic_csv(data,out/name/"validation_predictions.csv")


def run(device=None):
    import torch
    from importlib.util import find_spec
    missing=[x for x in ("catboost","tabm","rtdl_num_embeddings") if find_spec(x) is None]
    if missing: raise ImportError(f"Paquets manquants : {missing}")
    device=common.get_device(device);torch.set_num_threads(THREADS)
    root=ulb.project_root();out=root/"Results"/"Revised"/"Calibration_CV"
    out.mkdir(parents=True,exist_ok=True)
    with acquire_lock(out/"calibration.lock"):
        cfgs=configs(root)
        # Vérification du développement historique sans utiliser le test.
        x,labels=ulb.load_development(root);del x
        fs=folds_for(root,labels)
        y,predictions,sources=bootstrap.load_ulb(root)
        assert set(predictions)==set(MODELS)
        assert np.array_equal(y,labels[ulb.TRAIN_END:])
        cv_y=np.concatenate([np.asarray(f["y_eval"],dtype=np.int64).reshape(-1) for f in fs])
        cv_indices=np.concatenate([np.asarray(f["eval_indices"],dtype=np.int64) for f in fs])
        assert len(cv_y)==148955 and int(cv_y.sum())==218 and len(y)==42558 and int(y.sum())==55
        print(f"Calibration OOF : {len(cv_y)} transactions / {int(cv_y.sum())} fraudes",flush=True)
        print(f"Évaluation externe : {len(y)} transactions / {int(y.sum())} fraudes",flush=True)
        print(f"Device : {device} | {len(MODELS)} modèles, 5 graines, 3 folds",flush=True)
        source_hash={s["model"]:sha(Path(s["source"])) for s in sources}
        data=root/"Preprocessing"/"Revised"
        manifest=dict(version="ulb_cv_platt_v1",configs=cfgs,source_hash=source_hash,
                    code_hash={Path(m.__file__).name:sha(Path(m.__file__)) for m in (legacy,common,ulb,bootstrap,calibration)},
                    self_hash=sha(Path(__file__)),data_hash={f:sha(data/f) for f in ("protocol.pkl","temporal_folds.pkl")},
                    label_hash=digest(labels.tolist()),device=str(device),
                    gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                    seeds=SEEDS,models=MODELS,batch=BATCH,epsilon=calibration.EPS,
                    versions={p:md.version(p) for p in ("numpy","pandas","scipy","scikit-learn",
                              "torch","tabm","rtdl-num-embeddings","catboost")})
        mp=out/"run_manifest.pkl"
        if mp.is_file():
            if digest(joblib.load(mp))!=digest(manifest):
                raise RuntimeError("Manifeste différent. Ne pas mélanger des expériences.")
        else:
            if any(p.name!="calibration.lock" for p in out.iterdir()):
                raise RuntimeError("Dossier non vide sans manifeste.")
            atomic_dump(manifest,mp)
        sig0=digest(manifest)
        atomic_csv(pd.DataFrame(sources),out/"prediction_sources.csv")
        cv=pd.DataFrame([dict(model=n,AP_CV=c["mean_ap"],std_CV=c["std_ap"]) for n,c in cfgs.items()])
        rows=[];done=0
        with threadpool_limits(limits=THREADS):
            for name in MODELS:
                cfg=cfgs[name]; records={}
                for seed in SEEDS:
                    dest=out/name/f"seed_{seed}";dest.mkdir(parents=True,exist_ok=True)
                    sig=digest([sig0,name,seed])
                    path=dest/"calibration.pkl"
                    pe=predictions[name][seed]
                    if path.exists():
                        rec=joblib.load(path)
                        assert rec["signature"]==sig and np.array_equal(rec["y_true"],y)
                        assert np.array_equal(rec["proba_raw"],pe)
                        print(f"{name} | {seed} : calibration reprise",flush=True)
                    else:
                        pcv=np.concatenate([fold_prediction(name,cfg,seed,f,i,dest,sig,device)
                                            for i,f in enumerate(fs,1)])
                        assert len(pcv)==len(cv_y)
                        cal,pcal,met=calibrate_external(pcv,cv_y,pe,y)
                        met.update(model=name,seed=seed)
                        rec=dict(signature=sig,calibrator=cal,epsilon=calibration.EPS,
                                 calibration_source="temporal_cv_oof",metrics=met,
                                 row=np.arange(len(y)),y_true=y,proba_raw=pe,proba_cal=pcal,
                                 cv_indices=cv_indices)
                        atomic_dump(rec,path)
                    records[seed]=rec
                    rows.append(rec["metrics"]);done+=1
                    s=calibration.write_tables(out,rows,cv)
                    write_predictions(out,name,records,y)
                    row=rec["metrics"]
                    print(f"{done}/85 calibrations | {name} {seed} | Brier {row['Brier_raw']:.6f} -> {row['Brier_cal']:.6f} | log-loss {row['LogLoss_raw']:.6f} -> {row['LogLoss_cal']:.6f}",flush=True)
        assert done==len(MODELS)*len(SEEDS)==85
        assert len(s)==17 and (s.seeds_completed==5).all()
        atomic_dump(dict(signature=sig0,models=MODELS,seeds=SEEDS,folds=255,
                         calibration_source="temporal_cv_oof"),out/"completed.pkl")
        print("Calibration CV ULB terminée. Aucun score sur le test final.",flush=True)
        return s
