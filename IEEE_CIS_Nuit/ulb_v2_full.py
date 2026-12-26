"""V2 Full ULB Revised : recherche exploratoire puis calibration et bootstrap.
Aucune lecture des artefacts contenant le test, aucune évaluation finale.
"""
from pathlib import Path
import time
import importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
import ieee_common as legacy
import ieee_common_v2 as common
import ulb_stratified as ulb
import ulb_cv_calibration as ucal
import bootstrap_ap as boot
from ieee_common import atomic_dump, atomic_csv, atomic_torch, read_pt, digest, sha, SEEDS, THREADS
from run_ieee_night import acquire_lock

NAME="TabM_V2_Full"
N_TRIALS=20
EPOCHS=50
BATCH=1024
SPACE=dict(k=[4,8,16],n_blocks=[1,3],d_block=[64,128,256],
           dropout=[0.,.35],lr=[1e-4,5e-3],wd=[1e-6,1e-2])

def suggest(t):
    return dict(k=t.suggest_categorical("k",SPACE["k"]),
                n_blocks=t.suggest_int("n_blocks",*SPACE["n_blocks"]),
                d_block=t.suggest_categorical("d_block",SPACE["d_block"]),
                dropout=t.suggest_float("dropout",*SPACE["dropout"]),
                lr=t.suggest_float("lr",*SPACE["lr"],log=True),
                wd=t.suggest_float("wd",*SPACE["wd"],log=True),loss="bce")

def reference(root):
    c=joblib.load(root/"Results"/"Revised"/"TabM_V1_V2"/"V2"/"best_config.pkl")
    p={k:c["params"][k] for k in SPACE}
    for k in ("k","d_block"):assert p[k] in SPACE[k]
    for k in ("n_blocks","dropout","lr","wd"):assert SPACE[k][0]<=p[k]<=SPACE[k][1]
    return p,c

def fit(p,x,y,seed,epochs,progress,sig,device,ev=None):
    """Un seul entraîneur : CV avec courbe AP, puis refit à époque fixée."""
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    common.seed_all(seed,device)
    x=torch.as_tensor(np.asarray(x),dtype=torch.float32)
    y=torch.as_tensor(np.asarray(y),dtype=torch.float32).reshape(-1,1)
    model=ulb.make_model("V2",p,x,device)
    opt=torch.optim.AdamW(model.parameters(),lr=p["lr"],weight_decay=p["wd"])
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(x,y),batch_size=BATCH,shuffle=True,generator=gen,num_workers=0)
    start=0;history=[];elapsed=0.
    if progress.exists():
        c=read_pt(progress)
        assert c["signature"]==sig and c["p"]==p and c["seed"]==seed and c["epochs"]==epochs
        start=int(c["epoch"]);history=list(c["history"]);elapsed=float(c["seconds"])
        assert 0<=start<=epochs and len(history)==(start if ev is not None else 0)
        model.load_state_dict(c["model"]);opt.load_state_dict(c["optimizer"])
        gen.set_state(c["generator"]);torch.set_rng_state(c["torch_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(c["cuda_rng"])
        del c
        print(f"Reprise : époque {start}/{epochs}",flush=True)
    xe=None if ev is None else torch.as_tensor(np.asarray(ev[0]),dtype=torch.float32)
    t0=time.perf_counter()
    for epoch in range(start+1,epochs+1):
        model.train()
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss=common.loss_neural(model(x_num=xb),yb,p)
            if not torch.isfinite(loss).item():raise FloatingPointError("Loss non finie.")
            loss.backward();opt.step()
        if ev is not None:
            q=predict(model,xe,device)
            history.append(float(average_precision_score(ev[1],q)))
        if device.type=="cuda":torch.cuda.synchronize(device)
        atomic_torch(dict(signature=sig,p=p,seed=seed,epochs=epochs,epoch=epoch,
                    history=history,seconds=elapsed+time.perf_counter()-t0,
                    model=common.cpu_state(model),optimizer=opt.state_dict(),
                    generator=gen.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None),progress)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f"{NAME} | époque {epoch}/{epochs}"+(f" | AP={history[-1]:.6f}" if history else ""),flush=True)
    return model,history,elapsed+time.perf_counter()-t0

def predict(model,x,device):
    import torch
    model.eval();q=[]
    with torch.inference_mode():
        for xb in torch.as_tensor(x,dtype=torch.float32).split(BATCH):
            q.append(model(x_num=xb.to(device)).sigmoid().mean(dim=1).reshape(-1).cpu())
    p=torch.cat(q).numpy()
    return ucal.calibration.valid_probs(p,len(x))

def prepare(root):
    x,y=ulb.load_development(root)
    fs=ucal.folds_for(root,y)
    return x,y,fs

def setup(root,out,device,initial,ref):
    import torch
    data=root/"Preprocessing"/"Revised"
    manifest=dict(version="V2_Full_Revised_v1",space=SPACE,n_trials=N_TRIALS,epochs=EPOCHS,
                  seeds=SEEDS,batch=BATCH,smote=.35,loss="bce",initial=initial,reference=ref,
                  data={n:sha(data/n) for n in ("protocol.pkl","temporal_folds.pkl")},
                  # Hash des lignes de développement calculé séparément par run().
                  code={Path(m.__file__).name:sha(Path(m.__file__)) for m in (legacy,common,ulb,ucal)},
                  self_hash=sha(Path(__file__)),device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                  packages={p:md.version(p) for p in ("numpy","pandas","torch","tabm","scikit-learn","imbalanced-learn","optuna")})
    return manifest

def study_for(out,sig,initial,evaluate):
    """20 essais COMPLETE, y compris référence et variante dropout nul."""
    import optuna
    from optuna.trial import TrialState
    from sqlalchemy.engine import URL
    db=URL.create("sqlite",database=str(out/"study.db")).render_as_string(hide_password=False)
    st=optuna.create_study(study_name="V2_Full_Revised_v1",storage=db,direction="maximize",
              sampler=optuna.samplers.TPESampler(seed=42),load_if_exists=True)
    assert st.user_attrs.get("signature",sig)==sig
    st.set_user_attr("signature",sig)
    trials=st.get_trials(deepcopy=False)
    if not trials:
        st.enqueue_trial(initial)
        st.enqueue_trial(dict(initial,dropout=0.))
    else:
        st.sampler=optuna.samplers.TPESampler(seed=42+len(trials))
        pending={digest(t.params) for t in trials if t.state==TrialState.COMPLETE}
        pending.update(digest(t.system_attrs.get("fixed_params",{})) for t in trials if t.state==TrialState.WAITING)
        for t in trials:
            if t.state==TrialState.RUNNING:st.tell(t.number,state=TrialState.FAIL)
            if (t.state==TrialState.RUNNING or (t.state==TrialState.FAIL and t.user_attrs.get("interrupted"))) and set(t.params)==set(SPACE):
                if digest(t.params) not in pending:
                    st.enqueue_trial(t.params);pending.add(digest(t.params))
    def count():return len(st.get_trials(deepcopy=False,states=(TrialState.COMPLETE,)))
    def objective(t):
        p=suggest(t)
        if any(t.params==q.params for q in st.get_trials(deepcopy=False,states=(TrialState.COMPLETE,))):
            raise optuna.TrialPruned("Configuration identique déjà évaluée.")
        print("Essai",t.number,p,flush=True)
        try:r=evaluate(p,t.number)
        except KeyboardInterrupt:
            t.set_user_attr("interrupted",True);raise
        t.set_user_attr("summary",r)
        return r["mean_ap"]
    def after(s,t):
        atomic_csv(s.trials_dataframe(),out/"cv_results.csv")
        print(f"{count()}/{N_TRIALS} essais réussis",flush=True)
    assert count()<=N_TRIALS
    while count()<N_TRIALS:
        if len(st.trials)>=100:raise RuntimeError("Trop d'essais interrompus/en échec.")
        st.optimize(objective,n_trials=1,catch=(FloatingPointError,),callbacks=[after],gc_after_trial=True)
    cfg=st.best_trial.user_attrs["summary"]
    atomic_dump(cfg,out/"best_config.pkl")
    atomic_csv(st.trials_dataframe(),out/"cv_results.csv")
    return cfg

def run(device=None):
    import torch
    from imblearn.over_sampling import BorderlineSMOTE
    device=common.get_device(device);torch.set_num_threads(THREADS)
    root=ulb.project_root();out=root/"Results"/"Revised"/NAME
    out.mkdir(parents=True,exist_ok=True)
    with acquire_lock(out/"run.lock"),threadpool_limits(limits=THREADS):
        x,y,fs=prepare(root)
        initial,ref=reference(root)
        import hashlib
        h=hashlib.sha256();h.update(x.tobytes());h.update(y.tobytes())
        manifest=setup(root,out,device,initial,ref);manifest["development_sha"]=h.hexdigest()
        mp=out/"run_manifest.pkl"
        if mp.exists():
            assert digest(joblib.load(mp))==digest(manifest),"Manifeste différent."
        else:
            assert not any(p.name!="run.lock" for p in out.iterdir())
            atomic_dump(manifest,mp)
        sig0=digest(manifest)
        print("V2 Full | 20 essais | 3 folds | 50 époques max |",device,flush=True)
        def evaluate(p,number):
            folder=out/"Trials"/digest([sig0,p]);folder.mkdir(parents=True,exist_ok=True)
            hist=[]
            for i,f in enumerate(fs,1):
                path=folder/f"fold_{i}.pkl";progress=folder/f"fold_{i}_progress.pt"
                sig=digest([sig0,p,i])
                if path.exists():
                    rec=joblib.load(path);assert rec["signature"]==sig and len(rec["history"])==EPOCHS
                else:
                    print(f"Essai {number} | fold {i}/3",flush=True)
                    try:
                        model,history,seconds=fit(p,f["X_train_smote"],f["y_train_smote"],42,EPOCHS,
                            progress,sig,device,(f["X_eval"],f["y_eval"]))
                        rec=dict(signature=sig,history=history,seconds=seconds)
                        atomic_dump(rec,path)
                        del model
                        if progress.exists():progress.unlink()
                    except (torch.cuda.OutOfMemoryError,FloatingPointError) as e:
                        if progress.exists():progress.unlink()
                        raise FloatingPointError("Configuration non viable : "+str(e)) from None
                    finally:common.free_memory(device)
                hist.append(rec["history"])
            a=np.asarray(hist);j=int(a.mean(axis=0).argmax())
            return dict(params=p,epochs=j+1,mean_ap=float(a[:,j].mean()),
                        std_ap=float(a[:,j].std(ddof=1)),fold_ap=a[:,j].tolist(),smote=True,signature=sig0)
        cfg=study_for(out,sig0,initial,evaluate)
        print("Meilleure configuration CV :",cfg,flush=True)
        del fs
        # Reconstituer le train complet et la validation, sans test.
        scaler=StandardScaler().fit(x[:ulb.TRAIN_END])
        a=scaler.transform(x[:ulb.TRAIN_END]);b=scaler.transform(x[ulb.TRAIN_END:])
        t=y[:ulb.TRAIN_END];ye=y[ulb.TRAIN_END:]
        a,t=BorderlineSMOTE(sampling_strategy=.53846,kind="borderline-1",k_neighbors=5,
                           m_neighbors=10,random_state=42).fit_resample(a,t)
        assert abs(t.mean()-.35)<.001
        atomic_dump(scaler,out/"scaler.pkl");del x,y
        training=[];metrics=[];preds=[];alerts=[]
        output=pd.DataFrame({"y":ye})
        for seed in SEEDS:
            path=out/f"tabm_v2_full_seed_{seed}.pt";progress=out/f"seed_{seed}_progress.pt"
            sig=digest([sig0,cfg,seed,"refit"])
            if path.exists():
                ck=read_pt(path);assert ck["signature"]==sig and ck["config"]==cfg
                model=ulb.make_model("V2",cfg["params"],np.empty((1,29)),device)
                model.load_state_dict(ck["model_state_dict"])
            else:
                model,_,seconds=fit(cfg["params"],a,t,seed,cfg["epochs"],progress,sig,device)
                ck=dict(signature=sig,config=cfg,params=cfg["params"],epochs=cfg["epochs"],seed=seed,
                        model_state_dict=common.cpu_state(model),seconds=seconds,n_num_features=29,
                        arch_type="tabm",batch_size=BATCH,smote_ratio=.35)
                atomic_torch(ck,path)
            if progress.exists():progress.unlink()
            q=predict(model,b,device);output[f"{NAME}__{seed}"]=q
            row=dict(model=NAME,seed=seed,AP=average_precision_score(ye,q),
                     ROC_AUC=roc_auc_score(ye,q),Brier_raw=brier_score_loss(ye,q),
                     LogLoss_raw=log_loss(ye,q,labels=[0,1]),Brier_fraud_raw=float(np.mean((1-q[ye==1])**2)))
            metrics.append(row);training.append(dict(seed=seed,epochs=cfg["epochs"],seconds=ck["seconds"],checkpoint=path.name))
            order=np.lexsort((np.arange(len(q)),-q))
            for budget in (.001,.005):
                k=max(1,int(len(q)*budget));tp=int(ye[order[:k]].sum())
                alerts.append(dict(model=NAME,seed=seed,budget=budget,TP=tp,FP=k-tp,
                                   precision=tp/k,recall=tp/ye.sum(),F1=2*tp/(k+ye.sum())))
            atomic_csv(output,out/"validation_predictions.csv")
            atomic_csv(pd.DataFrame(metrics),out/"validation_metrics.csv")
            atomic_csv(pd.DataFrame(training),out/"training_runs.csv")
            atomic_csv(pd.DataFrame(alerts),out/"validation_alert_budgets.csv")
            print(row,flush=True)
            del model,ck;common.free_memory(device)
        m=pd.DataFrame(metrics)
        summary=pd.DataFrame([dict(model=NAME,AP_CV=cfg["mean_ap"],std_CV=cfg["std_ap"],
                      AP_external=m.AP.mean(),std_external=m.AP.std(ddof=1),epochs=cfg["epochs"])])
        atomic_csv(summary,out/"comparison_summary.csv")
        atomic_dump(dict(signature=sig0,config=cfg,models=len(SEEDS)),out/"completed.pkl")
        print("V2 Full terminé. Le test final reste intact.",flush=True)
        return summary

def calibrate_and_compare(device=None):
    import torch
    device=common.get_device(device);torch.set_num_threads(THREADS)
    root=ulb.project_root();src=root/"Results"/"Revised"/NAME;out=src/"Calibration_CV"
    out.mkdir(parents=True,exist_ok=True)
    with acquire_lock(out/"calibration.lock"),threadpool_limits(limits=THREADS):
        cfg=joblib.load(src/"best_config.pkl");done=joblib.load(src/"completed.pkl")
        assert done["config"]==cfg and done["models"]==5
        trials=pd.read_csv(src/"cv_results.csv")
        assert (trials.state=="COMPLETE").sum()==N_TRIALS
        x,y,fs=prepare(root);del x
        ye=y[ulb.TRAIN_END:]
        cv_y=np.concatenate([f["y_eval"] for f in fs]).reshape(-1)
        _,pred=boot.read_wide(src/"validation_predictions.csv",[NAME],ye)
        pred=pred[NAME]
        sig0=digest(dict(version="V2_Full_cal_v1",cfg=cfg,source=sha(src/"validation_predictions.csv"),
                         folds=sha(root/"Preprocessing"/"Revised"/"temporal_folds.pkl"),
                         device=str(device),code=sha(Path(__file__)),helper=sha(Path(ucal.__file__)),
                         packages={p:md.version(p) for p in ("torch","tabm","numpy","scikit-learn")}))
        rows=[];recs={}
        cv=pd.DataFrame([dict(model=NAME,AP_CV=cfg["mean_ap"],std_CV=cfg["std_ap"])])
        for seed in SEEDS:
            dest=out/f"seed_{seed}";dest.mkdir(parents=True,exist_ok=True)
            sig=digest([sig0,seed]);path=dest/"calibration.pkl"
            pe=pred[seed]
            if path.exists():
                rec=joblib.load(path);assert rec["signature"]==sig and np.array_equal(rec["proba_raw"],pe)
            else:
                pcv=np.concatenate([ucal.fold_prediction(NAME,cfg,seed,f,i,dest,sig,device) for i,f in enumerate(fs,1)])
                cal,pcal,met=ucal.calibrate_external(pcv,cv_y,pe,ye)
                met.update(model=NAME,seed=seed)
                rec=dict(signature=sig,calibrator=cal,epsilon=ucal.calibration.EPS,metrics=met,
                         y_true=ye,proba_raw=pe,proba_cal=pcal,calibration_source="temporal_cv_oof")
                atomic_dump(rec,path)
            rows.append(rec["metrics"]);recs[seed]=rec
            summary=ucal.calibration.write_tables(out,rows,cv)
            print(seed,rec["metrics"],flush=True)
        wide=pd.DataFrame({"y":ye})
        for seed,r in recs.items():wide[f"raw__{seed}"]=r["proba_raw"];wide[f"cal__{seed}"]=r["proba_cal"]
        atomic_csv(wide,out/"validation_predictions.csv")
        # Bootstrap apparié sur les scores externes bruts : comparaison exploratoire.
        ey,old,sources=boot.load_ulb(root);assert np.array_equal(ey,ye)
        focused={NAME:pred,**{n:old[n] for n in ("V2","V4","TabM_PLE","CatBoost_Balanced","LR_standard")}}
        bdir=src/"Bootstrap_External";bdir.mkdir(exist_ok=True)
        names,points,sims,skipped=boot.bootstrap(ye,focused,1000,42)
        models,pairs,by_seed=boot.tables(names,points,sims)
        atomic_csv(models,bdir/"ap_confidence_intervals.csv")
        atomic_csv(pairs[pairs.reference.eq(NAME)],bdir/"paired_comparisons_focus.csv")
        atomic_csv(by_seed,bdir/"ap_by_seed.csv")
        atomic_csv(pd.DataFrame(sims,columns=names),bdir/"bootstrap_draws.csv")
        atomic_dump(dict(signature=sig0,calibrations=5,bootstrap=1000),out/"completed.pkl")
        return summary,models,pairs[pairs.reference.eq(NAME)]
