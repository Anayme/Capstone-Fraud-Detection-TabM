"""Outils communs aux expériences IEEE-CIS. Ne charge jamais le test final."""
from pathlib import Path
import os, gc, json, hashlib, time, random, importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

SEEDS=[42,123,2026,7,100]
N_TRIALS=20
EPOCHS=50
BATCH=512
THREADS=4
FIXED=dict(k=8,n_blocks=2,d_block=64,dropout=.2598528437324805)
STRATEGIES={"MLP_weighted":"weighted","TabM_V3":"bce","TabM_V4":"bce","TabM_V5":"weighted",
            "TabM_V6":"focal","TabM_V7":"adaptive","TabM_PLE":"weighted","TabM_Periodic":"weighted",
            "TabM_V7_Ablation":"adaptive"}

def root():
    candidates=[Path.cwd(),*Path.cwd().parents,Path(__file__).resolve().parent,*Path(__file__).resolve().parents,
                Path(r"D:\5IIR\Projet capstone")]
    r=next((p for p in candidates if (p/"Preprocessing"/"IEEE_CIS"/"protocol.pkl").is_file()),None)
    assert r is not None,"Prétraitement IEEE-CIS introuvable."
    return r

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for z in iter(lambda:f.read(8*1024*1024),b""):h.update(z)
    return h.hexdigest()
def atomic_dump(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    try:
        joblib.dump(obj,tmp,compress=1);os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()
def atomic_csv(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    try:
        df.to_csv(tmp,index=False);os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()
def atomic_torch(obj,path):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    try:
        torch.save(obj,tmp);os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()
def read_pt(p):
    import torch
    # Checkpoints locaux créés uniquement par ce code.
    return torch.load(p,map_location="cpu",weights_only=False)
def setup(name,extra,results_dir="Results"):
    R=root();D=R/"Preprocessing"/"IEEE_CIS";O=R/results_dir/"IEEE_CIS"/name
    O.mkdir(parents=True,exist_ok=True)
    p=joblib.load(D/"protocol.pkl")
    assert p["version"]=="IEEE_CIS_FDB67_temporal_v1"
    assert p["seeds"]==SEEDS and p["n_trials"]==N_TRIALS and p["n_splits"]==3
    manifest=dict(name=name,version="ieee_night_v1",preproc={f:sha(D/f) for f in ["protocol.pkl","temporal_folds.pkl","data_no_smote.pkl"]},
                  code_hash=sha(Path(__file__)),seeds=SEEDS,n_trials=N_TRIALS,extra=extra)
    m=O/"run_manifest.pkl";signature=digest(manifest)
    if m.exists():assert joblib.load(m)==manifest,"Manifeste différent : ne pas écraser une expérience existante."
    else:
        assert not any(O.iterdir()),"Résultats présents sans manifeste."
        atomic_dump(manifest,m)
    print(name,"| dossier :",O,flush=True)
    return D,O,p,signature
def load_folds(D):
    fs=joblib.load(D/"temporal_folds.pkl")
    assert len(fs)==3
    for i,f in enumerate(fs,1):
        assert f["fold"]==i and f["train_indices"][-1]<f["eval_indices"][0]
        assert f["preprocessor"]["fit_rows"]==len(f["y_train"])
        assert np.unique(f["y_train"]).size==np.unique(f["y_eval"]).size==2
        print(f"Fold {i}: train={len(f['y_train'])} ({sum(f['y_train'])} fraudes), éval={len(f['y_eval'])} ({sum(f['y_eval'])} fraudes)",flush=True)
    return fs
def load_base(D):
    b=joblib.load(D/"data_no_smote.pkl")
    assert "X_test" not in b and "y_test" not in b
    return b
def trial_study(name,O,signature,suggest,evaluate,initial=None):
    import optuna
    from optuna.trial import TrialState
    from sqlalchemy.engine import URL
    db=URL.create("sqlite",database=str(O/"study.db")).render_as_string(hide_password=False)
    study=optuna.create_study(study_name=name+"_ieee_v1",storage=db,direction="maximize",
              sampler=optuna.samplers.TPESampler(seed=42),load_if_exists=True)
    assert study.user_attrs.get("signature",signature)==signature
    study.set_user_attr("signature",signature)
    trials=study.get_trials(deepcopy=False)
    interrupted=[]
    for t in trials:
        if t.state==TrialState.RUNNING:
            interrupted.append(t.params);study.tell(t.number,state=TrialState.FAIL)
        elif t.state==TrialState.FAIL and t.user_attrs.get("interrupted"):
            interrupted.append(t.params)
    done={digest(t.params) for t in study.get_trials(deepcopy=False,states=(TrialState.COMPLETE,))}
    waiting={digest(t.system_attrs.get("fixed_params",{})) for t in study.get_trials(deepcopy=False,states=(TrialState.WAITING,))}
    if not study.trials and initial:study.enqueue_trial(initial)
    elif study.trials:
        study.sampler=optuna.samplers.TPESampler(seed=42+len(study.trials))
        for p in reversed(interrupted):
            if p and digest(p) not in done|waiting:
                study.enqueue_trial(p);break
    def objective(t):
        p=suggest(t)
        if any(t.params==old.params for old in study.get_trials(deepcopy=False,states=(TrialState.COMPLETE,))):
            raise optuna.TrialPruned("Configuration identique déjà évaluée")
        print(name,"essai",t.number,p,flush=True)
        try:s=evaluate(p,t.number)
        except KeyboardInterrupt:
            t.set_user_attr("interrupted",True);raise
        t.set_user_attr("summary",s)
        return s["mean_ap"]
    def count():return len(study.get_trials(deepcopy=False,states=(TrialState.COMPLETE,)))
    def cb(st,t):
        atomic_csv(st.trials_dataframe(),O/"cv_results.csv")
        print(f"{name}: {count()}/{N_TRIALS} essais réussis",flush=True)
    assert count()<=N_TRIALS
    while count()<N_TRIALS:
        if len(study.trials)>=100:raise RuntimeError("Trop de tentatives, vérifier les logs.")
        study.optimize(objective,n_trials=1,catch=(FloatingPointError,),callbacks=[cb],gc_after_trial=True)
    s=study.best_trial.user_attrs["summary"]
    atomic_dump(s,O/"best_config.pkl")
    atomic_csv(study.trials_dataframe(),O/"cv_results.csv")
    print(name,"meilleure configuration",s,flush=True)
    return s

def evaluate_scores(O,name,base,config,predict,training):
    y=np.asarray(base["y_val"],dtype=np.int64);ids=np.asarray(base["val_ids"],dtype=np.int64)
    assert len(ids)==len(y) and len(np.unique(ids))==len(ids)
    preds=[];metrics=[];budgets=[]
    for seed in SEEDS:
        p=np.asarray(predict(seed),dtype=np.float64).reshape(-1)
        assert len(p)==len(y) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        ap=float(average_precision_score(y,p))
        print(name,seed,"AP externe =",round(ap,6),flush=True)
        metrics.append(dict(model=name,seed=seed,AP=ap,ROC_AUC=roc_auc_score(y,p),
                            Brier_raw=brier_score_loss(y,p),LogLoss_raw=log_loss(y,p,labels=[0,1]),
                            Brier_fraud_raw=np.mean((1-p[y==1])**2)))
        preds.append(pd.DataFrame(dict(model=name,seed=seed,transaction_id=ids,y_true=y,proba=p)))
        order=np.lexsort((ids,-p))
        for budget in [0.001,0.005]:
            k=max(1,int(len(y)*budget));tp=int(y[order[:k]].sum());fp=k-tp
            budgets.append(dict(model=name,seed=seed,budget=budget,alerts=k,TP=tp,FP=fp,
                                precision=tp/k,recall=tp/y.sum(),F1=2*tp/(k+y.sum())))
    m=pd.DataFrame(metrics);b=pd.DataFrame(budgets)
    atomic_csv(m,O/"validation_metrics.csv");atomic_csv(b,O/"validation_alert_budgets.csv")
    atomic_csv(pd.concat(preds,ignore_index=True),O/"validation_predictions.csv")
    atomic_csv(pd.DataFrame(training),O/"training_runs.csv")
    summary=pd.DataFrame([dict(model=name,AP_CV=config["mean_ap"],std_CV=config["std_ap"],
                      AP_external=m.AP.mean(),std_external=m.AP.std(ddof=1),
                      epochs=config.get("epochs"),iterations=config.get("iterations"))])
    atomic_csv(summary,O/"comparison_summary.csv")
    atomic_dump(dict(model=name,config=config,models=len(training)),O/"completed.pkl")
    print(summary.to_string(index=False));print(m.drop(columns=["model","seed"]).agg(["mean","std"]))
    print("Aucune prédiction sur le test final.")

# ---------- CatBoost : traitement natif des six variables catégorielles ----------
def cat_frame(d,part):
    x=np.asarray(d[f"X_{part}"]);c=np.asarray(d[f"X_{part}_cat"])
    q=pd.DataFrame(x,columns=d["feature_names_num"])
    names=d["feature_names_cat"]
    for j,n in enumerate(names[:6]):
        q[n]=c[:,j].astype(np.int32)
    for j,n in enumerate(names[6:],6):
        q[n]=c[:,j].astype(np.int8)
    return q

def run_catboost():
    from catboost import CatBoostClassifier,Pool
    name="CatBoost_Balanced";max_iter=2000;period=10;patience=100
    D,O,proto,sig=setup(name,dict(versions={k:md.version(k) for k in ["catboost","optuna","scikit-learn"]},
                                 max_iter=max_iter,early_stop=patience,stage=period,weight="Balanced",threads=THREADS))
    fs=load_folds(D)
    def pools(f,part):
        return Pool(cat_frame(f,part),label=f[f"y_{part}"],cat_features=f["feature_names_cat"][:6])
    def params(p,seed,it):
        return dict(**p,iterations=it,loss_function="Logloss",eval_metric="PRAUC:type=Classic;use_weights=False",
                    auto_class_weights="Balanced",task_type="CPU",thread_count=THREADS,
                    random_seed=seed,verbose=False,allow_writing_files=False,bootstrap_type="Bayesian")
    def suggest(t):
        return dict(depth=t.suggest_int("depth",4,8),learning_rate=t.suggest_float("learning_rate",.01,.2,log=True),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg",.1,10,log=True),
                    random_strength=t.suggest_float("random_strength",.001,5,log=True),
                    bagging_temperature=t.suggest_float("bagging_temperature",0,2))
    def evaluate(p,number):
        folder=O/"Trials"/digest(dict(p=p,signature=sig));folder.mkdir(parents=True,exist_ok=True)
        histories=[]
        for f in fs:
            i=f["fold"];path=folder/f"fold_{i}.pkl"
            if path.exists():
                r=joblib.load(path);assert r["p"]==p and r["signature"]==sig
            else:
                start=time.perf_counter();print(f"{name} essai {number} | fold {i}/3",flush=True)
                tr,ev=pools(f,"train"),pools(f,"eval")
                model=CatBoostClassifier(**params(p,42,max_iter))
                model.fit(tr,eval_set=ev,use_best_model=False,early_stopping_rounds=patience,verbose=100)
                y=np.asarray(f["y_eval"]);a={1:float(average_precision_score(y,model.predict_proba(ev,ntree_end=1,thread_count=THREADS)[:,1]))}
                end=(model.tree_count_//period)*period
                if end>=period:
                    for j,pr in enumerate(model.staged_predict_proba(ev,ntree_end=end,eval_period=period,thread_count=THREADS),1):
                        a[j*period]=float(average_precision_score(y,pr[:,1]))
                assert all(np.isfinite(list(a.values())))
                r=dict(p=p,signature=sig,ap=a,seconds=time.perf_counter()-start,trees=model.tree_count_)
                atomic_dump(r,path);del tr,ev,model;gc.collect()
            histories.append(r["ap"])
            print(f"Fold {i} | AP max={max(r['ap'].values()):.6f} | arbres={r['trees']} | {r['seconds']:.1f}s",flush=True)
        common=sorted(set.intersection(*(set(a) for a in histories)))
        assert common
        ar=np.array([[a[j] for j in common] for a in histories]);ix=int(ar.mean(axis=0).argmax())
        return dict(params=p,iterations=common[ix],mean_ap=float(ar[:,ix].mean()),std_ap=float(ar[:,ix].std(ddof=1)),fold_ap=ar[:,ix].tolist(),signature=sig)
    cfg=trial_study(name,O,sig,suggest,evaluate,
                    dict(depth=7,learning_rate=.014854822,l2_leaf_reg=.8912768,random_strength=4.42082,bagging_temperature=.69527))
    del fs;gc.collect()
    base=load_base(D);tr=pools(base,"train");rows=[]
    for seed in SEEDS:
        path=O/f"catboost_seed_{seed}.cbm";meta=O/f"seed_{seed}_meta.pkl"
        if path.exists() and meta.exists():
            r=joblib.load(meta);assert r["signature"]==sig and r["config"]==cfg
        else:
            start=time.perf_counter();model=CatBoostClassifier(**params(cfg["params"],seed,cfg["iterations"]))
            model.fit(tr,verbose=False)
            tmp=path.with_name(path.stem+".tmp.cbm");model.save_model(str(tmp));os.replace(tmp,path)
            r=dict(signature=sig,config=cfg,seed=seed,seconds=time.perf_counter()-start,iterations=cfg["iterations"],checkpoint=path.name)
            atomic_dump(r,meta);del model
        rows.append({k:v for k,v in r.items() if k not in ("signature","config")})
        print(name,seed,r["seconds"],flush=True)
    del tr;gc.collect()
    ev=pools(base,"val")
    def predict(seed):
        model=CatBoostClassifier();model.load_model(str(O/f"catboost_seed_{seed}.cbm"))
        return model.predict_proba(ev,thread_count=THREADS)[:,1]
    evaluate_scores(O,name,base,cfg,predict,rows)

# ---------- MLP et TabM : réseaux numériques + catégories ----------
def get_device(device=None):
    import torch
    device=torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in ("cpu","cuda"):
        raise ValueError("Choisir cpu ou cuda.")
    if device.type=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible.")
        if device.index is None:
            device=torch.device("cuda",torch.cuda.current_device())
    return device

def free_memory(device):
    import torch
    gc.collect()
    if device.type=="cuda":
        torch.cuda.empty_cache()

def seed_all(seed,device=None):
    import torch
    device=get_device(device)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=="cuda":torch.cuda.manual_seed_all(seed)

def make_neural(name,p,d,bins=None,device=None):
    import torch
    from torch import nn
    device=get_device(device)
    nx=d["X_train"].shape[1];cards=list(map(int,d["cat_cardinalities"]))
    if name=="MLP_weighted":
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("offset",torch.tensor(np.r_[0,np.cumsum(cards[:5])],dtype=torch.long))
                self.nhot=sum(cards[:6]);layers=[];ni=nx+self.nhot+len(cards)-6
                for i in range(p["n_blocks"]):
                    layers.extend([nn.Linear(ni,p["width"]),nn.ReLU(),nn.Dropout(p["dropout"])]);ni=p["width"]
                self.net=nn.Sequential(*layers,nn.Linear(ni,1))
            def forward(self,x_num,x_cat):
                hot=x_num.new_zeros((len(x_num),self.nhot))
                hot.scatter_(1,x_cat[:,:6]+self.offset,1.)
                return self.net(torch.cat([x_num,hot,x_cat[:,6:].to(x_num.dtype)],dim=1)).unsqueeze(1)
        return MLP().to(device)
    from tabm import TabM
    emb=None
    if name=="TabM_PLE":
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings
        assert bins is not None
        emb=PiecewiseLinearEmbeddings(bins,p["d_embedding"],activation=False,version="B")
    elif name=="TabM_Periodic":
        from rtdl_num_embeddings import PeriodicEmbeddings
        emb=PeriodicEmbeddings(nx,p["d_embedding"],n_frequencies=p["n_frequencies"],
                            frequency_init_scale=p["frequency_init_scale"],activation=True,lite=True)
    return TabM.make(n_num_features=nx,cat_cardinalities=cards,d_out=1,k=p["k"],n_blocks=p["n_blocks"],
                d_block=p["d_block"],dropout=p["dropout"],arch_type="tabm",num_embeddings=emb).to(device)

def loss_neural(z,y,p):
    import torch
    import torch.nn.functional as F
    t=y.reshape(-1,1,1).expand_as(z)
    mode=p["loss"]
    if mode=="bce":return F.binary_cross_entropy_with_logits(z,t)
    if mode=="weighted":return F.binary_cross_entropy_with_logits(z,t,pos_weight=z.new_tensor(p["pos_weight"]))
    ce=F.binary_cross_entropy_with_logits(z,t,reduction="none")
    if mode=="focal":
        pt=torch.exp(-ce)
        alpha=torch.where(t==1,p["alpha"],1-p["alpha"])
        return (alpha*(1-pt).clamp_min(1e-6).pow(p["gamma"])*ce).mean()
    if mode=="adaptive":
        with torch.no_grad():
            difficulty=(1-z.sigmoid().mean(dim=1,keepdim=True)).clamp(0,1)
            weight=torch.where(t==1,p["pos_weight"]*(1+p["strength"]*difficulty),1.)
        return (weight*ce).mean()
    raise ValueError(mode)

def tensors(d,part):
    import torch
    return (torch.from_numpy(np.array(d[f"X_{part}"],dtype=np.float32,copy=True)),
            torch.from_numpy(np.array(d[f"X_{part}_cat"],dtype=np.int64,copy=True)),
            torch.from_numpy(np.array(d[f"y_{part}"],dtype=np.float32,copy=True)))
def neural_predict(model,xx):
    import torch
    device=next(model.parameters()).device
    x,c,y=xx;model.eval();ans=[]
    with torch.inference_mode():
        for start in range(0,len(x),BATCH):
            z=model(x_num=x[start:start+BATCH].to(device),x_cat=c[start:start+BATCH].to(device))
            ans.append(z.sigmoid().mean(dim=1).reshape(-1).cpu())
    a=torch.cat(ans).numpy()
    if not np.isfinite(a).all():raise FloatingPointError("Scores non finis.")
    return a

def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def fit_neural(name,p,d,seed,epochs,progress,sig,eval_part=None,device=None):
    import torch
    device=get_device(device)
    seed_all(seed,device)
    train=tensors(d,"train");ev=tensors(d,eval_part) if eval_part else None
    x,c,y=train
    bins=None
    if name=="TabM_PLE":
        from rtdl_num_embeddings import compute_bins
        bins=[b.detach().cpu().clone() for b in compute_bins(x,n_bins=int(p["n_bins"]))]
        assert len(bins)==x.shape[1] and all(len(b)>=2 for b in bins)
    model=make_neural(name,p,d,bins,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=p["lr"],weight_decay=p["wd"])
    gen=torch.Generator().manual_seed(seed)
    start_epoch=0;history=[];prior_seconds=0.
    if progress.exists():
        ck=read_pt(progress)
        assert ck["signature"]==sig and ck["p"]==p and ck["seed"]==seed and ck["epochs"]==epochs
        model.load_state_dict(ck["model"]);optimizer.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"]);torch.set_rng_state(ck["torch_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start_epoch=ck["epoch"];history=ck["history"];prior_seconds=ck["seconds"]
        print(f"Reprise à l'époque {start_epoch}/{epochs}",flush=True)
        del ck
    start=time.perf_counter()
    for epoch in range(start_epoch+1,epochs+1):
        model.train();permutation=torch.randperm(len(x),generator=gen)
        for ix in permutation.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            z=model(x_num=x[ix].to(device),x_cat=c[ix].to(device))
            loss=loss_neural(z,y[ix].to(device),p)
            if not torch.isfinite(loss).item():raise FloatingPointError("Loss non finie.")
            loss.backward();optimizer.step()
        if ev is not None:
            ap=float(average_precision_score(d[f"y_{eval_part}"],neural_predict(model,ev)));history.append(ap)
        if device.type=="cuda":torch.cuda.synchronize(device)
        seconds=prior_seconds+time.perf_counter()-start
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f"{name} | époque {epoch}/{epochs}"+(f" | AP={history[-1]:.6f}" if ev is not None else "")+
                  f" | {seconds:.1f}s",flush=True)
        # Sauvegarde par époque, permet de reprendre une interruption sans refaire les époques terminées.
        atomic_torch(dict(signature=sig,p=p,seed=seed,epochs=epochs,epoch=epoch,history=history,
                          seconds=seconds,model=cpu_state(model),optimizer=optimizer.state_dict(),
                          generator=gen.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else []),progress)
    params=sum(v.numel() for v in model.parameters() if v.requires_grad)
    return model,bins,history,prior_seconds+time.perf_counter()-start,params

def suggestions(name,t):
    p=dict(loss=STRATEGIES[name],lr=t.suggest_float("lr",1e-4,5e-3,log=True),
           wd=t.suggest_float("wd",1e-6,1e-2,log=True))
    if name=="MLP_weighted":
        p.update(n_blocks=t.suggest_int("n_blocks",1,3),width=t.suggest_categorical("width",[64,128,256]),
                 dropout=t.suggest_float("dropout",0,.3))
    else:p.update(FIXED)
    if p["loss"] in ("weighted","adaptive"):p["pos_weight"]=t.suggest_float("pos_weight",1,1000,log=True)
    if p["loss"]=="focal":p.update(alpha=t.suggest_float("alpha",.2,.95),gamma=t.suggest_float("gamma",.5,5))
    if p["loss"]=="adaptive":p["strength"]=t.suggest_float("strength",.1,5)
    if name in ("TabM_PLE","TabM_Periodic"):p["d_embedding"]=t.suggest_int("d_embedding",8,32,step=8)
    if name=="TabM_PLE":p["n_bins"]=t.suggest_int("n_bins",2,128,log=True)
    if name=="TabM_Periodic":p.update(n_frequencies=t.suggest_int("n_frequencies",2,128,log=True),
                                       frequency_init_scale=t.suggest_float("frequency_init_scale",.01,.5,log=True))
    return p

def run_neural(name,device=None):
    import torch
    import torch.nn.functional as F
    device=get_device(device)
    torch.set_num_threads(THREADS)
    versions={k:md.version(k) for k in ["torch","optuna","scikit-learn"]}
    if name!="MLP_weighted":versions["tabm"]=md.version("tabm")
    if name in ("TabM_PLE","TabM_Periodic"):versions["rtdl-num-embeddings"]=md.version("rtdl-num-embeddings")
    D,O,proto,sig=setup(name,dict(versions=versions,epochs=EPOCHS,batch=BATCH,fixed=FIXED,loss=STRATEGIES[name],device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None),results_dir="Results_Portables")
    fs=load_folds(D)
    init=dict(lr=.00105021,wd=.000679658)
    if name=="MLP_weighted":init.update(n_blocks=3,width=128,dropout=.256138757)
    if STRATEGIES[name] in ("weighted","adaptive"):init["pos_weight"]=15.865436
    if STRATEGIES[name]=="focal":init.update(alpha=.75,gamma=2.)
    if STRATEGIES[name]=="adaptive":init["strength"]=1.
    if name in ("TabM_PLE","TabM_Periodic"):init["d_embedding"]=16
    if name=="TabM_PLE":init["n_bins"]=16
    if name=="TabM_Periodic":init.update(n_frequencies=16,frequency_init_scale=.01)
    # Test du forward/backward avec une petite batch avant la recherche.
    smoke=dict(**FIXED,**init,loss=STRATEGIES[name]) if name!="MLP_weighted" else dict(**init,loss="weighted")
    if name=="TabM_V7_Ablation":smoke["strength"]=0.
    first=fs[0];bins=None
    if name=="TabM_PLE":
        from rtdl_num_embeddings import compute_bins
        bins=compute_bins(torch.as_tensor(first["X_train"]),n_bins=16)
    model=make_neural(name,smoke,first,bins,device=device)
    x=torch.as_tensor(first["X_train"][:BATCH],device=device)
    c=torch.as_tensor(first["X_train_cat"][:BATCH].astype(np.int64),device=device)
    y=torch.as_tensor(first["y_train"][:BATCH],dtype=torch.float32,device=device)
    z=model(x_num=x,x_cat=c);assert z.shape==(len(x),1 if name=="MLP_weighted" else FIXED["k"],1)
    l=loss_neural(z,y,smoke);assert torch.isfinite(l).item();l.backward()
    assert all(torch.isfinite(v.grad).all().item() for v in model.parameters() if v.grad is not None)
    del model,x,c,y,z,l,bins;free_memory(device)
    print(f"Forward/backward {device} : OK",flush=True)

    def evaluate(p,num,epochs=EPOCHS,fixed_epoch=False):
        folder=O/"Trials"/digest(dict(p=p,signature=sig,epochs=epochs))
        folder.mkdir(parents=True,exist_ok=True);histories=[]
        for f in fs:
            i=f["fold"];path=folder/f"fold_{i}.pkl";progress=folder/f"fold_{i}_progress.pt"
            if path.is_file():
                r=joblib.load(path);assert r["signature"]==sig and r["p"]==p and len(r["history"])==epochs
                print(f"Fold {i} sauvegardé : repris",flush=True)
            else:
                print(f"{name} essai {num} | fold {i}/3",flush=True)
                try:
                    m,b,h,seconds,npar=fit_neural(name,p,f,42,epochs,progress,sig,"eval",device=device)
                    r=dict(p=p,signature=sig,history=h,seconds=seconds,n_parameters=npar)
                    atomic_dump(r,path)
                    if progress.exists():progress.unlink()
                    del m,b
                except FloatingPointError:
                    if progress.exists():progress.unlink()
                    raise
                finally:
                    free_memory(device)
            histories.append(r["history"])
            print(f"Fold {i} AP max={max(r['history']):.6f} | {r['seconds']:.1f}s",flush=True)
        ar=np.asarray(histories);j=epochs-1 if fixed_epoch else int(ar.mean(axis=0).argmax())
        return dict(params=p,epochs=j+1,mean_ap=float(ar[:,j].mean()),std_ap=float(ar[:,j].std(ddof=1)),
                    fold_ap=ar[:,j].tolist(),signature=sig)
    if name=="TabM_V7_Ablation":
        ref=joblib.load(O.parent/"TabM_V7"/"best_config.pkl")
        p=dict(ref["params"],strength=0.)
        cfg=evaluate(p,"ablation",ref["epochs"],fixed_epoch=True);atomic_dump(cfg,O/"best_config.pkl")
    elif name=="TabM_V3":
        p=dict(**FIXED,loss="bce",lr=.0010502105436744284,wd=.0006796578090758161)
        cfg=evaluate(p,"fixed");atomic_dump(cfg,O/"best_config.pkl")
    else:
        cfg=trial_study(name,O,sig,lambda t:suggestions(name,t),evaluate,init)
    del fs,first;free_memory(device)
    base=load_base(D);rows=[]
    for seed in SEEDS:
        path=O/f"{name.lower()}_seed_{seed}.pt";progress=O/f"seed_{seed}_progress.pt"
        if path.exists():
            ck=read_pt(path);assert ck["signature"]==sig and ck["config"]==cfg and ck["seed"]==seed
            print(name,seed,"déjà sauvegardé",flush=True)
        else:
            m,b,h,s,npar=fit_neural(name,cfg["params"],base,seed,cfg["epochs"],progress,sig,device=device)
            ck=dict(signature=sig,config=cfg,seed=seed,model=cpu_state(m),bins=b,seconds=s,n_parameters=npar,
                    numerical_names=base["feature_names_num"],cat_cardinalities=base["cat_cardinalities"])
            atomic_torch(ck,path)
            if progress.exists():progress.unlink()
            del m,b;free_memory(device)
        rows.append(dict(seed=seed,epochs=cfg["epochs"],seconds=ck["seconds"],trainable_parameters=ck["n_parameters"],checkpoint=path.name))
        print(name,seed,ck["seconds"],flush=True);del ck
    ev=tensors(base,"val")
    def predict(seed):
        ck=read_pt(O/f"{name.lower()}_seed_{seed}.pt")
        assert ck["signature"]==sig and ck["config"]==cfg
        m=make_neural(name,cfg["params"],base,ck["bins"],device=device);m.load_state_dict(ck["model"])
        a=neural_predict(m,ev);del m,ck;free_memory(device)
        return a
    evaluate_scores(O,name,base,cfg,predict,rows)

# ---------- Calibration commune (validation externe uniquement) ----------
def run_calibration():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from scipy.special import logit
    from threadpoolctl import threadpool_limits
    R=root();D=R/"Preprocessing"/"IEEE_CIS";RES=R/"Results"/"IEEE_CIS";O=RES/"Calibration"
    O.mkdir(parents=True,exist_ok=True)
    names=["LogisticRegression","CatBoost_Balanced","MLP_weighted","TabM_V3","TabM_V4","TabM_V5","TabM_V6",
           "TabM_V7","TabM_PLE","TabM_Periodic","TabM_V7_Ablation"]
    base=load_base(D)
    y=np.asarray(base["y_val"],dtype=np.int64);ids=np.asarray(base["val_ids"],dtype=np.int64)
    del base
    splitter=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(ids,y))
    scores=[];budgets=[];all_pred=[]
    summary=[]
    for name in names:
        folder=RES/name;path=folder/"validation_predictions.csv"
        if not path.exists():raise FileNotFoundError(f"Expérience non terminée : {name}")
        if name!="LogisticRegression":assert (folder/"completed.pkl").exists(),f"Expérience non terminée : {name}"
        df=pd.read_csv(path)
        assert set(df.columns)>={"model","seed","transaction_id","y_true","proba"}
        for (model,seed),g in df.groupby(["model","seed"],sort=False):
            assert len(g)==len(y) and g.transaction_id.is_unique
            g=g.set_index("transaction_id").loc[ids]
            assert np.array_equal(g.y_true.to_numpy(),y)
            p=g.proba.to_numpy(dtype=float)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            x=logit(np.clip(p,1e-7,1-1e-7)).reshape(-1,1)
            pc=np.empty(len(p))
            with threadpool_limits(limits=THREADS):
                for a,b in splitter:
                    cal=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000).fit(x[a],y[a])
                    pc[b]=cal.predict_proba(x[b])[:,1]
                cal=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000).fit(x,y)
            atomic_dump(dict(model=cal,epsilon=1e-7,seed=int(seed),name=model,source="validation externe uniquement",
                             fixed_ids_hash=digest(ids.tolist())),O/f"platt_{model}_seed_{seed}.pkl")
            s=dict(model=model,seed=seed,AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),
                   AP_cal_oof=average_precision_score(y,pc),
                   Brier_raw=brier_score_loss(y,p),Brier_cal_oof=brier_score_loss(y,pc),
                   LogLoss_raw=log_loss(y,p,labels=[0,1]),LogLoss_cal_oof=log_loss(y,pc,labels=[0,1]),
                   Brier_fraud_raw=np.mean((1-p[y==1])**2),Brier_fraud_cal_oof=np.mean((1-pc[y==1])**2))
            scores.append(s)
            all_pred.append(pd.DataFrame(dict(model=model,seed=seed,transaction_id=ids,y_true=y,proba=p,proba_cal_oof=pc)))
            order=np.lexsort((ids,-p))
            for budget in [.001,.005]:
                k=max(1,int(len(y)*budget));tp=int(y[order[:k]].sum())
                budgets.append(dict(model=model,seed=seed,budget=budget,alerts=k,TP=tp,FP=k-tp,
                                    precision=tp/k,recall=tp/y.sum(),F1=2*tp/(k+y.sum())))
            print(model,seed,"AP =",round(s["AP"],6),flush=True)
        dfc=pd.read_csv(folder/"comparison_summary.csv")
        summary.append(dfc)
    m=pd.DataFrame(scores);assert m.groupby("model")["seed"].apply(lambda x:set(x)==set(SEEDS)).all()
    assert len(m)==12*len(SEEDS)  # 2 LR + 10 autres variantes
    b=pd.DataFrame(budgets)
    atomic_csv(m,O/"calibration_metrics.csv");atomic_csv(b,O/"alert_budgets.csv")
    atomic_csv(pd.concat(all_pred,ignore_index=True),O/"validation_predictions.csv")
    s=m.groupby("model").agg({c:["mean","std"] for c in m.columns if c not in ["model","seed"]})
    s.columns=["_".join(x) for x in s.columns];s=s.reset_index()
    cv=pd.concat(summary,ignore_index=True)
    s=s.merge(cv[["model","AP_CV","std_CV"]],on="model",validate="one_to_one").sort_values("AP_CV",ascending=False)
    atomic_csv(s,O/"global_summary.csv")
    print(s[["model","AP_CV","AP_mean","Brier_raw_mean","Brier_cal_oof_mean","Brier_fraud_raw_mean","Brier_fraud_cal_oof_mean"]].to_string(index=False))
    print("Calibration terminée. Aucun chargement ni évaluation du test final.")
