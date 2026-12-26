"""Evaluation finale des huit configurations figees par le notebook 19.
Ne reentraine aucun modele, n'ajuste aucun calibrateur, ne choisit rien sur test.
Prevol sur validation externe; sauvegarde atomique de chaque graine.
"""
from pathlib import Path
from datetime import datetime, timezone
import gc
import json
import time
import importlib.metadata as md
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

import final_selection as fs
import ieee_common as legacy
import ieee_common_v2 as common
import ieee_cv_calibration as calmod
import ulb_stratified as ulb
import bootstrap_ap as boot
from run_ieee_night import acquire_lock

EXPECTED = {
    "ULB_Revised": {"TabM_PLE", "CatBoost_Balanced", "MLP", "LR_balanced_audit"},
    "IEEE_CIS": {"TabM_PLE_Full", "CatBoost_Balanced", "MLP_weighted", "LR_standard"},
}
ULB_FEATURES=[f"V{i}" for i in range(1,29)]+["Amount"]
TH=legacy.THREADS
SEEDS=fs.SEEDS
METRICS=["AP","ROC_AUC","Brier","LogLoss","Brier_fraud"]

def check(ok,msg):
    fs.require(bool(ok),msg)

def stamp():
    return datetime.now(timezone.utc).isoformat()

def write_json(p,obj):
    fs.atomic_file(p,fs.encode(obj))

def write_csv(p,t):
    fs.atomic_file(p,t.to_csv(index=False,lineterminator="\n").encode("utf-8"))

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))

def ensure_same(path,obj):
    if path.exists():
        check(read_json(path)==obj,f"Manifeste incompatible : {path}. Ne pas effacer les resultats.")
    else:
        write_json(path,obj)

def prob(p,n):
    p=calmod.valid_probs(p,n)
    return p

def validate_labels(y,n):
    y=np.asarray(y).reshape(-1)
    check(len(y)==n and np.isin(y,[0,1]).all() and len(np.unique(y))==2,"Labels ou effectif invalides.")
    return y.astype(np.int64)

def as_data(x,y,ids,cat=None,prep=None):
    x=np.asarray(x)
    y=validate_labels(y,len(x));ids=np.asarray(ids,dtype=np.int64).reshape(-1)
    check(x.ndim==2 and np.isfinite(x).all() and len(ids)==len(x) and len(np.unique(ids))==len(x),
          "Matrice ou identifiants invalides.")
    d=dict(X_eval=x,y_eval=y,eval_ids=ids,X_train=np.empty((0,x.shape[1]),dtype=x.dtype))
    if cat is not None:
        c=np.asarray(cat);cards=np.asarray(prep["cat_cardinalities"])
        check(c.shape==(len(x),len(cards)) and (c>=0).all() and (c<cards[None,:]).all(),"Categories invalides.")
        d.update(X_eval_cat=c,feature_names_num=list(prep["numerical_names"]),
                 feature_names_cat=list(prep["categorical_names"]),cat_cardinalities=list(cards))
    return d

def ieee_transform(frame,prep,protocol):
    # Reproduction exacte de preprocessing_ieee_cis.ipynb.
    num=list(protocol["numeric_features"]);cat_names=list(protocol["categorical_features"])
    check(list(prep["source_features"])==list(protocol["feature_names"]) and len(cat_names)==6,
          "Schema IEEE incompatible.")
    x=frame[num].to_numpy(dtype=np.float32,copy=True)
    x[~np.isfinite(x)]=np.nan
    j=num.index("TransactionAmt")
    check(not np.any(x[:,j][np.isfinite(x[:,j])]<0),"TransactionAmt negatif.")
    x[:,j]=np.log1p(x[:,j])
    miss=np.isnan(x)
    x=np.where(miss,prep["median"][None,:],x)
    keep=prep["keep"]
    z=((x[:,keep]-prep["mean"])/prep["scale"]).astype(np.float32)
    c=np.empty((len(frame),len(cat_names)+len(num)),dtype=np.uint16)
    for i,name in enumerate(cat_names):
        raw=frame[name].astype("string")
        codes=raw.map(prep["vocab"][name]).fillna(0).to_numpy(dtype=np.uint16)
        codes[raw.isna().to_numpy()]=1
        c[:,i]=codes
    c[:,len(cat_names):]=miss.astype(np.uint16)
    check(np.isfinite(z).all() and (c.max(axis=0)<np.asarray(prep["cat_cardinalities"])).all(),
          "Transformation IEEE invalide.")
    return np.ascontiguousarray(z),np.ascontiguousarray(c)

def val_data(R,dataset):
    if dataset=="ULB_Revised":
        p=R/"Preprocessing"/"Revised"
        protocol=joblib.load(p/"protocol.pkl")
        check(protocol["seeds"]==SEEDS and list(protocol["feature_names"])==ULB_FEATURES
              and protocol["amount_policy"]=="log1p","Protocole ULB divergent.")
        # Le module historique lit le prefixe de developpement exclusivement
        # pour construire les entrees; pas de chargement du pickle contenant le test.
        x,y=ulb.load_development(R)
        scaler=joblib.load(p/"scaler.pkl")
        check(int(scaler.n_samples_seen_)==ulb.TRAIN_END,"Scaler ULB non ajuste sur le train historique.")
        x_val=scaler.transform(x[ulb.TRAIN_END:])
        check(x_val.shape==(42558,29) and y[ulb.TRAIN_END:].sum()==55,"Validation ULB divergente.")
        return as_data(x_val,y[ulb.TRAIN_END:],np.arange(42558)),dict(protocol=protocol)
    p=R/"Preprocessing"/"IEEE_CIS"
    protocol=joblib.load(p/"protocol.pkl")
    prep=joblib.load(p/"preprocessor.pkl")
    check(protocol["version"]=="IEEE_CIS_FDB67_temporal_v1" and protocol["seeds"]==SEEDS,
          "Protocole IEEE incompatible.")
    check(prep["fit_rows"]==protocol["train_end"] and prep["fit_last_dt"]==protocol["train_last_dt"],
          "Preprocesseur non ajuste sur le train IEEE.")
    b=legacy.load_base(p)
    raw=joblib.load(p/"unscaled_data.pkl")["val"]
    x,c=ieee_transform(raw,prep,protocol)
    y=raw.isFraud.to_numpy(dtype=np.int64);ids=raw.TransactionID.to_numpy(dtype=np.int64)
    check(len(y)==88581 and y.sum()==3042,"Validation IEEE divergente.")
    check(np.array_equal(x,b["X_val"]) and np.array_equal(c,b["X_val_cat"]) and
          np.array_equal(y,b["y_val"]) and np.array_equal(ids,b["val_ids"]),
          "La transformation IEEE ne reproduit pas les donnees historiques.")
    check(list(prep["numerical_names"])==list(b["feature_names_num"])
          and list(prep["categorical_names"])==list(b["feature_names_cat"])
          and list(prep["cat_cardinalities"])==list(b["cat_cardinalities"]),"Schema IEEE divergent.")
    check(int(raw.TransactionDT.iloc[0])==protocol["val_first_dt"] and
          int(raw.TransactionDT.iloc[-1])==protocol["val_last_dt"],"Frontieres IEEE divergentes.")
    tr_ids=np.asarray(b["train_ids"],dtype=np.int64)
    check(len(tr_ids)==protocol["train_end"] and len(np.unique(tr_ids))==len(tr_ids) and
          not np.intersect1d(tr_ids,ids).size,"Identifiants IEEE train/val incompatibles.")
    return as_data(x,y,ids,c,prep),dict(protocol=protocol,prep=prep,train_ids=tr_ids)

def test_data(R,dataset,v,meta):
    # Cette fonction est appelee uniquement apres le prevol valide et le marqueur de lancement.
    if dataset=="ULB_Revised":
        p=R/"Preprocessing"/"Revised"
        b=joblib.load(p/"data_no_smote.pkl")
        u=joblib.load(p/"unscaled_data.pkl")
        a,z=int(u["train_end"]),int(u["val_end"]);n=len(u["y"])
        check((a,z,n)==(198607,241165,283726) and list(u["feature_names"])==ULB_FEATURES,
              "Frontieres ou variables ULB divergentes.")
        t=np.asarray(u["Time"])
        check(len(t)==n and np.all(t[1:]>=t[:-1]) and t[a-1]<t[a] and t[z-1]<t[z],
              "Ordre chronologique ULB divergent.")
        check(np.array_equal(b["y_val"],v["y_eval"]) and
              np.allclose(b["X_val"],v["X_eval"],rtol=1e-10,atol=1e-10),
              "Le pickle historique ULB differe de la validation reproduite.")
        y=np.asarray(b["y_test"],dtype=np.int64)
        x=np.asarray(b["X_test"])
        scaler=joblib.load(p/"scaler.pkl")
        expected=scaler.transform(np.asarray(u["X"])[z:])
        check(x.shape==(42561,29) and np.array_equal(y,np.asarray(u["y"])[z:]) and
              np.allclose(x,expected,rtol=1e-10,atol=1e-10),"Test ULB divergent du decoupage historique.")
        return as_data(x,y,np.arange(z,n))
    p=R/"Preprocessing"/"IEEE_CIS"
    raw=joblib.load(p/"test_final_raw.pkl")
    protocol=meta["protocol"];prep=meta["prep"];frame=raw["data"]
    check(raw["policy"]=="Ne charger qu'après sélection finale" and
          list(raw["feature_names"])==list(protocol["feature_names"]),"Fichier test IEEE incompatible.")
    n=int(protocol["rows"]-protocol["val_end"])
    check(n==88581 and len(frame)==n,"Effectif test IEEE divergent.")
    times=frame.TransactionDT.to_numpy(dtype=np.int64);ids=frame.TransactionID.to_numpy(dtype=np.int64)
    check(times[0]==protocol["test_first_dt"] and times[0]>protocol["val_last_dt"] and
          np.all(times[1:]>=times[:-1]) and np.all(ids[1:][times[1:]==times[:-1]]>ids[:-1][times[1:]==times[:-1]]),
          "Ordre chronologique IEEE divergent.")
    check(len(np.unique(ids))==n and not np.intersect1d(ids,v["eval_ids"]).size and
          not np.intersect1d(ids,meta["train_ids"]).size,"Chevauchement des partitions IEEE.")
    x,c=ieee_transform(frame,prep,protocol)
    return as_data(x,frame.isFraud.to_numpy(dtype=np.int64),ids,c,prep)

def make_predictor(R,w,art,d,device):
    # Les architectures correspondent aux checkpoints historiques, sans calcul de nouveaux bins.
    import torch
    name=w["model"];ds=w["dataset"];seed=art["seed"];path=R/art["checkpoint"]
    cfg=fs.get_config(ds,name,R/w["config_file"])
    ulb_mode=ds=="ULB_Revised"
    if name.startswith("LR_"):
        ck=joblib.load(path)
        if ulb_mode:
            m=ck
            check(np.isclose(m.C,cfg["params"]["C"],rtol=1e-12,atol=0) and
                  m.class_weight==cfg["params"]["class_weight"],"Configuration LR ULB divergente.")
        else:
            check(ck["config"]==cfg and ck["seed"]==seed and
                  list(ck["feature_names_num"])==list(d["feature_names_num"]) and
                  list(ck["cat_cardinalities"])==list(d["cat_cardinalities"]),"Checkpoint LR IEEE divergent.")
            m=ck["model"]
        def predict(data):
            x=data["X_eval"].astype(np.float64,copy=False) if ulb_mode else calmod.make_design(data,"eval")
            check(np.array_equal(m.classes_,[0,1]) and x.shape[1]==m.n_features_in_,"Entrees LR incompatibles.")
            return m.predict_proba(x)[:,1]
        return predict
    if name.startswith("CatBoost"):
        from catboost import CatBoostClassifier,Pool
        m=CatBoostClassifier();m.load_model(str(path))
        check(int(m.tree_count_)==int(cfg["iterations"]) and np.array_equal(m.classes_,[0,1]),
              "Checkpoint CatBoost divergent.")
        def predict(data):
            x=(data["X_eval"].astype(np.float32,copy=False) if ulb_mode else
               Pool(legacy.cat_frame(data,"eval"),cat_features=data["feature_names_cat"][:6]))
            return m.predict_proba(x,thread_count=TH)[:,1]
        return predict
    ck=legacy.read_pt(path)
    check(ck["seed"]==seed,"Graine du checkpoint divergente.")
    if ulb_mode:
        check(ck["params"]==cfg["params"] and ck["epochs"]==cfg["epochs"],"Checkpoint neuronal ULB divergent.")
        p=ck["params"]
        if name=="TabM_PLE":
            from tabm import TabM
            from rtdl_num_embeddings import PiecewiseLinearEmbeddings
            check(ck.get("embedding_name")==name and len(ck["bins"])==29,"Bins historiques absents.")
            emb=PiecewiseLinearEmbeddings(ck["bins"],p["d_embedding"],activation=False,version="B")
            m=TabM.make(n_num_features=29,cat_cardinalities=[],d_out=1,
                       k=p["k"],n_blocks=p["n_blocks"],d_block=p["d_block"],
                       dropout=p["dropout"],arch_type="tabm",num_embeddings=emb).to(device)
            batch=1024
        elif name=="MLP":
            m=ulb.make_model(name,p,d["X_eval"],device);batch=4096
        else: raise RuntimeError(f"Modele ULB non prevu : {name}")
        m.load_state_dict(ck["model_state_dict"],strict=True)
        def predict(data):
            x=torch.from_numpy(np.array(data["X_eval"],dtype=np.float32,copy=True))
            m.eval();ans=[]
            with torch.inference_mode():
                for xb in x.split(batch):
                    z=m(xb.to(device)) if name=="MLP" else m(x_num=xb.to(device))
                    q=z.sigmoid()
                    if name!="MLP":q=q.mean(dim=1)
                    ans.append(q.reshape(-1).cpu())
            return torch.cat(ans).numpy()
        return predict
    check(ck["config"]==cfg and list(ck["numerical_names"])==list(d["feature_names_num"]) and
          list(ck["cat_cardinalities"])==list(d["cat_cardinalities"]),"Checkpoint neuronal IEEE divergent.")
    m=common.make_neural(name,cfg["params"],d,ck["bins"],device)
    m.load_state_dict(ck["model"],strict=True)
    def predict(data):
        return common.neural_predict(m,common.tensors(data,"eval"))
    return predict

def apply_calibrator(rec,p):
    check(rec["calibration_source"]=="temporal_cv_oof" and rec["epsilon"]==1e-7,
          "Calibrateur non conforme au protocole.")
    return prob(rec["calibrator"].predict_proba(logit(np.clip(p,rec["epsilon"],1-rec["epsilon"])).reshape(-1,1))[:,1],len(p))

def historical_predictions(R,w,v):
    ds=w["dataset"];name=w["model"];y=v["y_eval"]
    if ds=="ULB_Revised":
        a=pd.read_csv(R/w["validation_predictions"])
        check(len(a)==len(y) and np.array_equal(a["row"].to_numpy(),v["eval_ids"]) and
              np.array_equal(a.y.to_numpy(),y),"Ordre de validation ULB divergent.")
        return {s:prob(a[f"raw__{s}"].to_numpy(),len(y)) for s in SEEDS}
    return calmod.external_for((R/w["validation_predictions"]).parent,name,v["eval_ids"],y)

def preflight(R,manifest,device):
    rows=[]
    for ds in EXPECTED:
        v,_=val_data(R,ds)
        for w in [w for w in manifest["selected"] if w["dataset"]==ds]:
            preds=historical_predictions(R,w,v)
            for a in w["artifacts"]:
                seed=a["seed"];name=w["model"];ref=preds[seed]
                pred=make_predictor(R,w,a,v,device)
                p=prob(pred(v),len(ref))
                rec=joblib.load(R/a["calibrator"])
                check(rec["metrics"]["seed"]==seed and rec["metrics"]["model"]==name and
                      np.array_equal(rec["y_true"],v["y_eval"]),"Calibrateur et validation non alignes.")
                key="row" if ds=="ULB_Revised" else "transaction_id"
                check(np.array_equal(rec[key],v["eval_ids"]),"Identifiants du calibrateur divergents.")
                if ds=="ULB_Revised":
                    check(np.allclose(rec["proba_raw"],ref,rtol=0,atol=1e-7),"Ancre ULB divergente.")
                # Controle du calibrateur sur les scores historiques, sans fit.
                q=apply_calibrator(rec,ref)
                check(np.allclose(q,rec["proba_cal"],rtol=1e-7,atol=1e-7),
                      f"Calibration historique non reproduite : {ds}/{name}/{seed}")
                ap_ref=average_precision_score(v["y_eval"],ref)
                ap_new=average_precision_score(v["y_eval"],p)
                neural=w["family"] in ("TabM","MLP")
                atol,rtol=(1e-5,2e-5) if neural else (1e-7,1e-7)
                check(np.allclose(p,ref,atol=atol,rtol=rtol) and abs(ap_new-ap_ref)<=0.001,
                      f"Validation non reproduite : {ds}/{name}/{seed}, max delta={np.max(np.abs(p-ref)):.8g}, AP={ap_new:.8f} vs {ap_ref:.8f}. Test non ouvert.")
                row=dict(dataset=ds,model=name,seed=seed,AP_saved=ap_ref,AP_reproduced=ap_new,
                         max_abs_diff=float(np.max(np.abs(p-ref))),mean_abs_diff=float(np.mean(np.abs(p-ref))),
                         max_calibrator_diff=float(np.max(np.abs(q-rec["proba_cal"]))),passed=True)
                rows.append(row)
                print(f"Prevol {len(rows)}/40 | {ds} {name} {seed} | AP={ap_new:.6f} | OK",flush=True)
                del pred,rec,p,q
                common.free_memory(device)
        del v
        gc.collect()
    check(len(rows)==40,"Prevol incomplet.")
    return pd.DataFrame(rows)

def metrics(y,p):
    return dict(AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),
                Brier=brier_score_loss(y,p),LogLoss=log_loss(y,p,labels=[0,1]),
                Brier_fraud=float(np.mean((1-p[y==1])**2)))

def alerts(y,p,ids,budget):
    k=max(1,int(np.floor(len(y)*budget)))
    order=np.lexsort((ids,-p));tp=int(y[order[:k]].sum());fp=k-tp;fn=int(y.sum())-tp
    return dict(budget=budget,alerts=k,TP=tp,FP=fp,FN=fn,precision=tp/k,recall=tp/int(y.sum()),
                F1=2*tp/(k+int(y.sum())))

def summarize(rows,groups,values):
    table=pd.DataFrame(rows).groupby(groups,sort=False)[values].agg(["mean","std"])
    table.columns=["_".join(c) for c in table.columns]
    return table.reset_index()

def valid_cache(obj,sig,ds,name,seed,d):
    check(obj["run_signature"]==sig and obj["dataset"]==ds and obj["model"]==name and obj["seed"]==seed and
          np.array_equal(obj["ids"],d["eval_ids"]) and np.array_equal(obj["y"],d["y_eval"]),
          f"Cache incompatible : {ds}/{name}/{seed}")
    return prob(obj["raw"],len(d["y_eval"])),prob(obj["platt_cv"],len(d["y_eval"]))

def evaluate_dataset(R,out,manifest,sig,ds,device):
    v,meta=val_data(R,ds)
    d=test_data(R,ds,v,meta)
    del v,meta;gc.collect()
    y=d["y_eval"];ids=d["eval_ids"];n=len(y);n_pos=int(y.sum())
    print(f"Test final {ds} : {n} transactions; {n_pos} fraudes",flush=True)
    rows=[];budget_rows=[];raws={}
    for w in [w for w in manifest["selected"] if w["dataset"]==ds]:
        name=w["model"];raws[name]={}
        for a in w["artifacts"]:
            seed=a["seed"]
            cache=out/"Predictions"/ds/name/f"seed_{seed}.pkl"
            hashfile=cache.with_suffix(".sha256")
            cache.parent.mkdir(parents=True,exist_ok=True)
            if cache.exists():
                if hashfile.exists():
                    check(hashfile.read_text(encoding="ascii").strip()==fs.sha(cache),"Cache de predictions modifie.")
                obj=joblib.load(cache)
                p,q=valid_cache(obj,sig,ds,name,seed,d)
                if not hashfile.exists():
                    fs.atomic_file(hashfile,(fs.sha(cache)+"\n").encode("ascii"))
                print(f"{ds} {name} seed {seed} | predictions deja sauvegardees",flush=True)
            else:
                check(not hashfile.exists(),f"Empreinte orpheline : {hashfile}")
                pred=make_predictor(R,w,a,d,device);p=prob(pred(d),n)
                rec=joblib.load(R/a["calibrator"]);q=apply_calibrator(rec,p)
                obj=dict(run_signature=sig,dataset=ds,model=name,seed=seed,ids=ids,y=y,raw=p,platt_cv=q)
                legacy.atomic_dump(obj,cache)
                fs.atomic_file(hashfile,(fs.sha(cache)+"\n").encode("ascii"))
                print(f"{ds} {name} seed {seed} | predictions sauvegardees",flush=True)
                del pred,rec;common.free_memory(device)
            raws[name][seed]=p
            for mode,pr in [("raw",p),("platt_cv",q)]:
                r=dict(dataset=ds,family=w["family"],model=name,seed=seed,score=mode)
                rows.append(dict(r,n=n,n_fraud=n_pos,**metrics(y,pr)))
                # Memes budgets pour les scores bruts et calibres; aucune selection de seuil sur test.
                for budget in fs.EVALUATION["alert_budgets"]:
                    budget_rows.append(dict(r,**alerts(y,pr,ids,budget)))
            del obj,p,q
    check(len(rows)==40 and len(budget_rows)==80,"Evaluation incomplete.")
    # Bootstrap apparié deja utilise sur la validation externe; mêmes graines et mêmes tirages.
    bpath=out/"Bootstrap"/ds/"bootstrap.pkl";bpath.parent.mkdir(parents=True,exist_ok=True)
    bhash=bpath.with_suffix(".sha256")
    if bpath.exists():
        if bhash.exists():
            check(bhash.read_text(encoding="ascii").strip()==fs.sha(bpath),"Cache bootstrap modifie.")
        b=joblib.load(bpath);check(b["signature"]==sig and b["dataset"]==ds and b["replications"]==1000,
                                 "Cache bootstrap incompatible.")
        names,points,sims,skipped=b["result"]
    else:
        check(not bhash.exists(),"Empreinte bootstrap orpheline.")
        names,points,sims,skipped=boot.bootstrap(y,raws,B=1000,seed=42)
        legacy.atomic_dump(dict(signature=sig,dataset=ds,replications=1000,
                                result=(names,points,sims,skipped)),bpath)
    check(set(names)==set(raws) and np.asarray(sims).shape==(1000,4) and np.asarray(points).shape==(4,5),
          "Bootstrap incomplet.")
    exact=np.array([[average_precision_score(y,raws[name][s]) for s in SEEDS] for name in names])
    check(np.isfinite(sims).all() and ((sims>=0)&(sims<=1)).all() and
          np.allclose(points,exact,rtol=0,atol=1e-12),"Bootstrap incompatible avec les predictions figees.")
    if not bhash.exists():
        fs.atomic_file(bhash,(fs.sha(bpath)+"\n").encode("ascii"))
    models,pairs,byseed=boot.tables(names,points,sims)
    models.insert(0,"dataset",ds);pairs.insert(0,"dataset",ds);byseed.insert(0,"dataset",ds)
    write_csv(bpath.parent/"ap_confidence_intervals.csv",models)
    write_csv(bpath.parent/"paired_comparisons.csv",pairs)
    write_csv(bpath.parent/"ap_by_seed.csv",byseed)
    write_csv(bpath.parent/"bootstrap_draws.csv",pd.DataFrame(sims,columns=names))
    return rows,budget_rows,models,pairs,dict(dataset=ds,transactions=n,frauds=n_pos,fraud_rate=n_pos/n,
                                           bootstrap_degenerate_draws=int(skipped))

def environment(device):
    import torch
    return dict(device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                versions={n:md.version(n) for n in ("numpy","pandas","scipy","scikit-learn","joblib","torch",
                        "catboost","tabm","rtdl-num-embeddings")})

def get_run_manifest(R,out,device):
    files=["ULB/creditcard.csv","Preprocessing/Revised/data_no_smote.pkl","Preprocessing/Revised/unscaled_data.pkl",
           "Preprocessing/IEEE_CIS/data_no_smote.pkl","Preprocessing/IEEE_CIS/unscaled_data.pkl",
           "Preprocessing/IEEE_CIS/test_final_raw.pkl"]
    # Empreintes des sources de test seulement apres prevol. Aucune modification de fichiers de donnees.
    return dict(schema="final_test_v1",
        selection_sha256=fs.sha(R/"Results"/"Final_Selection"/"selection_manifest.json"),
        code_sha256=fs.sha(Path(__file__)),
        preflight_sha256=fs.sha(out/"validation_replay.csv"),
        environment=environment(device),test_input_sha256={n:fs.sha(R/n) for n in files},
        evaluation=fs.EVALUATION)

def build_comparison(summary,intervals,manifest,dataset_info):
    c=pd.DataFrame([{k:w[k] for k in ("dataset","family","model","AP_CV","std_CV","seeds_completed")}
                    for w in manifest["selected"]])
    rows=[]
    for w in manifest["selected"]:
        ds=w["dataset"];n=w["model"];fam=w["family"]
        sr=summary[(summary.dataset==ds)&(summary.model==n)]
        check(len(sr)==2,"Synthese incomplete.")
        one=dict(dataset=ds,family=fam,model=n)
        for mode in ("raw","platt_cv"):
            r=sr[sr.score==mode].iloc[0]
            for metric in METRICS:
                for agg in ("mean","std"):
                    one[f"{metric}_{mode}_{agg}"]=r[f"{metric}_{agg}"]
        rows.append(one)
    out=c.merge(pd.DataFrame(rows),on=["dataset","family","model"],validate="one_to_one")
    intervals=intervals.rename(columns={"CI_low":"AP_raw_CI_low","CI_high":"AP_raw_CI_high"})
    out=out.merge(intervals[["dataset","model","AP_raw_CI_low","AP_raw_CI_high"]],on=["dataset","model"],validate="one_to_one")
    return out.merge(dataset_info[["dataset","transactions","frauds","fraud_rate"]],on="dataset",validate="many_to_one")

def load_completed(out,marker,selection_digest):
    rec=read_json(marker)
    check(rec["selection_sha256"]==selection_digest and rec["models"]==8 and rec["predictions"]==40,
          "Marqueur final incompatible.")
    for name,digest in rec["sha256"].items():
        check(fs.sha(out/name)==digest,f"Resultat final modifie : {name}")
    print("Evaluation deja terminee : lecture des tableaux existants, aucune nouvelle prediction.",flush=True)
    return tuple(pd.read_csv(out/p) for p in ("final_comparison.csv","alert_summary.csv","paired_comparisons.csv","dataset_summary.csv"))

def run(device=None):
    import torch
    R=fs.root();out=R/"Results"/"Final_Test";out.mkdir(parents=True,exist_ok=True)
    with acquire_lock(out/"evaluation.lock"),threadpool_limits(limits=TH):
        manifest=fs.verify_manifest(R)
        for ds,names in EXPECTED.items():
            actual=[w for w in manifest["selected"] if w["dataset"]==ds]
            check(len(actual)==4 and set(w["model"] for w in actual)==names and
                  all([a["seed"] for a in w["artifacts"]]==SEEDS for w in actual),
                  "La selection ne correspond pas aux huit modeles verifies. Arret avant test.")
        selection_digest=fs.sha(R/"Results"/"Final_Selection"/"selection_manifest.json")
        completed=out/"completed.json"
        if completed.exists():
            return load_completed(out,completed,selection_digest)
        device=common.get_device(device);torch.set_num_threads(TH)
        mp=out/"run_manifest.json";replay=out/"validation_replay.csv"
        if mp.exists():
            check(replay.is_file(),"Prevol manquant : ne pas relancer le test.")
            expected=get_run_manifest(R,out,device)
            ensure_same(mp,expected)
            print("Reprise du run final fige : les predictions deja sauvegardees ne sont pas refaites.",flush=True)
        else:
            check(not (out/"Predictions").exists() and not (out/"Bootstrap").exists(),
                  "Resultats sans manifeste : ne pas ecraser.")
            print("=== PREVOL SUR VALIDATION EXTERNE : aucun calcul sur le test final ===",flush=True)
            pre=preflight(R,manifest,device)
            check(len(pre)==40 and pre.passed.all(),"Prevol incomplet.")
            write_csv(replay,pre)
            # Tous les modeles sont maintenant verifies. Figer le run avant toute prediction du test.
            expected=get_run_manifest(R,out,device)
            ensure_same(mp,expected)
        sig=fs.sha(mp)
        print("=== EVALUATION FINALE FIGEE : 4 familles x 2 jeux x 5 graines ===",flush=True)
        rows=[];budgets=[];ci=[];pairs=[];info=[]
        for ds in EXPECTED:
            r,b,c,p,i=evaluate_dataset(R,out,manifest,sig,ds,device)
            rows.extend(r);budgets.extend(b);ci.append(c);pairs.append(p);info.append(i)
        check(len(rows)==80 and len(budgets)==160,"Resultats finaux incomplets.")
        m=pd.DataFrame(rows);a=pd.DataFrame(budgets)
        keys=["dataset","family","model","score"]
        summary=summarize(rows,keys,METRICS)
        alert_summary=summarize(budgets,keys+["budget"],["alerts","TP","FP","FN","precision","recall","F1"])
        intervals=pd.concat(ci,ignore_index=True);pairwise=pd.concat(pairs,ignore_index=True);ds_info=pd.DataFrame(info)
        counts=m.groupby(["dataset","family","model","score"]).seed.agg(lambda x: set(x))
        check(len(counts)==16 and all(s==set(SEEDS) for s in counts),"Graines de test incompletes.")
        comparison=build_comparison(summary,intervals,manifest,ds_info)
        tables={"metrics_by_seed.csv":m,"metrics_summary.csv":summary,"alerts_by_seed.csv":a,
                "alert_summary.csv":alert_summary,"ap_confidence_intervals.csv":intervals,
                "paired_comparisons.csv":pairwise,"dataset_summary.csv":ds_info,"final_comparison.csv":comparison}
        for name,table in tables.items():write_csv(out/name,table)
        # Verifier que les entrees historiques sont toujours identiques.
        fs.verify_manifest(R)
        check(get_run_manifest(R,out,device)==expected,"Source ou environnement modifie pendant l'evaluation.")
        pred_files=sorted((out/"Predictions").rglob("seed_*.pkl"))
        check(len(pred_files)==40,"Nombre de caches attendu : 40.")
        hashes={name:fs.sha(out/name) for name in [*tables,"validation_replay.csv","run_manifest.json"]}
        for p in pred_files:
            digest=fs.sha(p)
            check(p.with_suffix(".sha256").read_text(encoding="ascii").strip()==digest,"Cache de predictions modifie.")
            hashes[p.relative_to(out).as_posix()]=digest
        for ds in EXPECTED:
            bp=out/"Bootstrap"/ds/"bootstrap.pkl"
            digest=fs.sha(bp)
            check(bp.with_suffix(".sha256").read_text(encoding="ascii").strip()==digest,"Cache bootstrap modifie.")
            hashes[bp.relative_to(out).as_posix()]=digest
            for fname in ("ap_confidence_intervals.csv","paired_comparisons.csv","ap_by_seed.csv","bootstrap_draws.csv"):
                pp=bp.parent/fname;hashes[pp.relative_to(out).as_posix()]=fs.sha(pp)
        write_json(completed,dict(schema="final_test_completed_v1",created_utc=stamp(),
                   selection_sha256=selection_digest,run_signature=sig,models=8,predictions=40,sha256=hashes))
        print("Evaluation finale terminee. Aucun refit, aucune nouvelle selection.",flush=True)
        print("Resultats :",out,flush=True)
        return comparison,alert_summary,pairwise,ds_info
