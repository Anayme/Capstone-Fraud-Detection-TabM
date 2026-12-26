"""Complément IEEE-CIS demandé après le test historique.
Aucun entraînement ou recalibrage. Nouveau CatBoost uniquement, configuration
déjà figée sur CV. Préserve intégralement les résultats de Final_Test.
"""
from pathlib import Path
import json, time
from itertools import combinations
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score
from ieee_common import root, sha, digest, atomic_dump, atomic_csv, cat_frame, SEEDS, THREADS
from run_ieee_night import acquire_lock
from saved_predictions_followup import metric_row

DATASET = "IEEE_CIS"
TABM = "TabM_PLE_Full"
OLD = "CatBoost_Balanced"
NEW = "CatBoost_Balanced_Full"
ENSEMBLE = "Ensemble_TabM_CatBoost_Full"
MODELS = [TABM, NEW, OLD, "MLP_weighted", "LR_standard"]
BLOCK_HOURS = (24,12,48)
B = 1000
BOOT_SEED = 42

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def check_sha(path, expected):
    require(sha(path)==expected, f"Empreinte divergente : {path}")

def probabilities(x,n):
    p=np.asarray(x,dtype=float).reshape(-1)
    require(len(p)==n and np.isfinite(p).all() and np.all((p>=0)&(p<=1)), "Probabilités invalides")
    return p

def aligned(ids,y,rec,key):
    require(np.array_equal(ids,rec[key]) and np.array_equal(y,rec["y_true"] if "y_true" in rec else rec["y"]),
            "Identifiants / labels divergents")

def freeze(path,obj):
    if path.exists():
        require(joblib.load(path)==obj, f"Manifeste différent : {path}. Conserver les fichiers existants.")
    else: atomic_dump(obj,path)
    return digest(obj)

def paths(R,name,seed):
    res=R/"Results"/DATASET
    folder=res/("LogisticRegression" if name.startswith("LR_") else name)
    cal=folder/"Calibration_CV" if name==NEW else res/"Calibration_CV"/name
    return folder,cal/f"seed_{seed}"/"calibration.pkl"

def historical_marker(R):
    f=R/"Results"/"Final_Test";p=f/"completed.json"
    rec=json.loads(p.read_text(encoding="utf-8"))
    require(rec["schema"]=="final_test_completed_v1" and rec["models"]==8 and rec["predictions"]==40,
            "Test historique incomplet")
    hist=f/"run_manifest.json";check_sha(hist,rec["sha256"]["run_manifest.json"])
    require(rec["run_signature"]==sha(hist),"Signature historique divergente")
    return f,rec,json.loads(hist.read_text(encoding="utf-8"))

def historical_prediction(R,name,seed,oldmark):
    f=R/"Results"/"Final_Test"
    p=f/"Predictions"/DATASET/name/f"seed_{seed}.pkl"
    check_sha(p,oldmark["sha256"][p.relative_to(f).as_posix()])
    require(p.with_suffix(".sha256").read_text(encoding="ascii").strip()==sha(p),"Cache historique divergent")
    o=joblib.load(p)
    require(o["run_signature"]==oldmark["run_signature"] and o["model"]==name and o["seed"]==seed
            and o["dataset"]==DATASET,"Métadonnées historiques divergentes")
    return o

def assemble(part,y,raw,cal):
    rows=[]
    for name in MODELS:
        for seed in SEEDS:
            for score,p in (("raw",raw[name][seed]),("platt_cv",cal[name][seed])):
                rows.append(dict(partition=part,model=name,seed=seed,score=score,**metric_row(y,p)))
    for seed in SEEDS:
        p=.5*cal[TABM][seed]+.5*cal[NEW][seed]
        rows.append(dict(partition=part,model=ENSEMBLE,seed=seed,score="platt_cv",**metric_row(y,p)))
    return rows

def check_new(R,O,cfg,manifest):
    from catboost_followup import MAX_ITER, N_TRIALS
    require(manifest["max_iter"]==MAX_ITER==4000 and manifest["trials"]==N_TRIALS==20, "Budget non conforme")
    sig=digest(manifest)
    done=joblib.load(O/"completed.pkl")
    require(done["config"]==cfg and done["models"]==len(SEEDS) and cfg["signature"]==sig,"CatBoost non terminé")
    cv=pd.read_csv(O/"cv_results.csv");good=cv[cv.state.eq("COMPLETE")]
    require(len(good)==20 and np.isclose(good.value.max(),cfg["mean_ap"],atol=1e-12,rtol=0),"Configuration CV non valide")
    best=good.sort_values("value",ascending=False).iloc[0]
    for k,v in cfg["params"].items():
        require(np.isclose(float(best["params_"+k]),float(v),atol=1e-10,rtol=1e-10),f"Paramètre divergent : {k}")
    for f,hs in manifest["data"].items():check_sha(R/"Preprocessing"/DATASET/f,hs)
    require(manifest["code"]==sha(Path(__file__).with_name("catboost_followup.py")),"Module de recherche modifié")
    require(manifest["legacy"]==sha(Path(__file__).with_name("ieee_common.py")),"Module historique modifié")
    cdone=joblib.load(O/"Calibration_CV"/"completed.pkl")
    require(cdone["model"]==NEW and cdone["seeds"]==SEEDS and cdone["source"]=="temporal_cv_oof","Calibration incomplète")
    return sig

def run_followup():
    from catboost import CatBoostClassifier, Pool
    import final_test_evaluation as ft
    import ieee_cv_calibration as cm
    R=root();res=R/"Results"/DATASET;O=res/NEW
    dest=R/"Results"/"Final_Test_Followup";dest.mkdir(exist_ok=True)
    with acquire_lock(dest/"evaluation.lock"):
        old,oldmark,hist=historical_marker(R)
        cfg=joblib.load(O/"best_config.pkl");man=joblib.load(O/"run_manifest.pkl")
        sig=check_new(R,O,cfg,man)
        v,meta=ft.val_data(R,DATASET);vid=v["eval_ids"];vy=v["y_eval"]
        valraw={};valcal={};sources={};calrecs={}
        base_sig=dict(run=sig,config=cfg,cal_code=sha(Path(cm.__file__)),raw_sha=sha(O/"validation_predictions.csv"))
        require(joblib.load(O/"Calibration_CV"/"completed.pkl")["signature"]==digest(base_sig),"Calibration différente")
        for name in MODELS:
            folder,_=paths(R,name,SEEDS[0])
            path=folder/"validation_predictions.csv"
            sources[str(path.relative_to(R))]=sha(path)
            valraw[name]=cm.external_for(folder,name,vid,vy)
            valcal[name]={}
            for seed in SEEDS:
                _,cp=paths(R,name,seed);rec=joblib.load(cp)
                sources[str(cp.relative_to(R))]=sha(cp)
                aligned(vid,vy,rec,"transaction_id")
                require(rec["metrics"]["model"]==name and rec["metrics"]["seed"]==seed,"Calibrateur divergent")
                q=ft.apply_calibrator(rec,valraw[name][seed])
                require(np.allclose(q,rec["proba_cal"],rtol=1e-7,atol=1e-7),"Calibration externe non reproduite")
                valcal[name][seed]=q
                if name==NEW:
                    require(rec["signature"]==digest(dict(base_sig,seed=seed)),"Signature calibrateur nouveau divergente")
                    calrecs[seed]=rec
            d=pd.read_csv(folder/"comparison_summary.csv");r=d[d.model.eq(name)].iloc[0]
            ap=np.mean([average_precision_score(vy,valraw[name][s]) for s in SEEDS])
            require(np.isclose(ap,r.AP_external,atol=1e-10,rtol=0),"AP externe divergente")
        # Validation externe avant toute nouvelle prédiction sur le test.
        pre=[];saved={}
        pool=Pool(cat_frame(v,"eval"),cat_features=v["feature_names_cat"][:6])
        for seed in SEEDS:
            path=O/f"catboost_seed_{seed}.cbm";rec=joblib.load(O/f"seed_{seed}_meta.pkl")
            require(rec["signature"]==sig and rec["config"]==cfg and rec["seed"]==seed,"Checkpoint nouveau divergent")
            check_sha(path,rec["checkpoint_sha"]);sources[str(path.relative_to(R))]=sha(path)
            model=CatBoostClassifier();model.load_model(str(path))
            require(int(model.tree_count_)==int(cfg["iterations"]) and np.array_equal(model.classes_,[0,1]),"Arbres/classes divergents")
            p=probabilities(model.predict_proba(pool,thread_count=THREADS)[:,1],len(vy))
            ref=valraw[NEW][seed]
            require(np.allclose(p,ref,rtol=1e-7,atol=1e-7),"Prévol externe échoué. Test non ouvert.")
            pre.append(dict(seed=seed,AP_saved=average_precision_score(vy,ref),AP_reproduced=average_precision_score(vy,p),
                            max_abs_diff=float(np.max(np.abs(p-ref)))))
            saved[seed]=path
        atomic_csv(pd.DataFrame(pre),dest/"validation_replay.csv")
        sources[str((O/"best_config.pkl").relative_to(R))]=sha(O/"best_config.pkl")
        sources[str((O/"run_manifest.pkl").relative_to(R))]=sha(O/"run_manifest.pkl")
        for name in MODELS:
            if name==NEW:continue
            for s in SEEDS:
                path=old/"Predictions"/DATASET/name/f"seed_{s}.pkl"
                sources[str(path.relative_to(R))]=oldmark["sha256"][path.relative_to(old).as_posix()]
        # Règle fixée ici AVANT chargement du fichier de test, même si test historique déjà connu.
        plan=dict(version="ieee_followup_after_historical_test_v1",old_marker=sha(old/"completed.json"),
                  config=cfg, sources=sources, code=sha(Path(__file__)), models=MODELS,
                  ensemble="mean calibrated TabM PLE Full and CatBoost Balanced Full per seed, weights 0.5/0.5",
                  recall="empirical FPR <= 1%, descriptive only", blocks_hours=BLOCK_HOURS, draws=B, random_seed=BOOT_SEED,
                  test_sha=hist["test_input_sha256"]["Preprocessing/IEEE_CIS/test_final_raw.pkl"])
        run_sig=freeze(dest/"run_manifest.pkl",plan)
        # Lire/contrôler le même jeu de test; jamais emploi pour optimisation.
        D=R/"Preprocessing"/DATASET
        check_sha(D/"test_final_raw.pkl",plan["test_sha"])
        d=ft.test_data(R,DATASET,v,meta);tid=d["eval_ids"];ty=d["y_eval"]
        require((len(ty),int(ty.sum()))==(88581,3083),"Test divergent")
        test_raw={};test_cal={}
        for name in MODELS:
            if name==NEW:continue
            test_raw[name]={};test_cal[name]={}
            for seed in SEEDS:
                rec=historical_prediction(R,name,seed,oldmark);aligned(tid,ty,rec,"ids")
                test_raw[name][seed]=probabilities(rec["raw"],len(ty))
                test_cal[name][seed]=probabilities(rec["platt_cv"],len(ty))
        test_raw[NEW]={};test_cal[NEW]={}
        pool=Pool(cat_frame(d,"eval"),cat_features=d["feature_names_cat"][:6])
        for seed in SEEDS:
            path=dest/"Predictions"/NEW/f"seed_{seed}.pkl"
            if path.is_file():
                rec=joblib.load(path);require(rec["signature"]==run_sig and rec["seed"]==seed,"Prédictions complémentaires divergentes");aligned(tid,ty,rec,"ids")
                check_sha(path,path.with_suffix(".sha256").read_text(encoding="ascii").strip()) if path.with_suffix(".sha256").exists() else None
            else:
                model=CatBoostClassifier();model.load_model(str(saved[seed]))
                p=probabilities(model.predict_proba(pool,thread_count=THREADS)[:,1],len(ty))
                q=ft.apply_calibrator(calrecs[seed],p)
                rec=dict(signature=run_sig,seed=seed,ids=tid,y=ty,raw=p,platt_cv=q)
                atomic_dump(rec,path)
            ft.fs.atomic_file(path.with_suffix(".sha256"),(sha(path)+"\n").encode("ascii"))
            test_raw[NEW][seed]=probabilities(rec["raw"],len(ty));test_cal[NEW][seed]=probabilities(rec["platt_cv"],len(ty))
            require(np.allclose(test_cal[NEW][seed],ft.apply_calibrator(calrecs[seed],test_raw[NEW][seed]),rtol=1e-7,atol=1e-7),"Calibration test divergente")
            print(f"CatBoost Full : graine {seed} sauvegardée",flush=True)
        # Temps réels des transactions (pas d'hypothèse sur TransactionID).
        unscaled=joblib.load(D/"unscaled_data.pkl")["val"]
        test_frame=joblib.load(D/"test_final_raw.pkl")["data"]
        for frame,ids,y in ((unscaled,vid,vy),(test_frame,tid,ty)):
            require(np.array_equal(frame.TransactionID.to_numpy(),ids) and np.array_equal(frame.isFraud.to_numpy(),y),"Chronologie divergente")
        vm=unscaled.TransactionDT.to_numpy(dtype=np.int64);tm=test_frame.TransactionDT.to_numpy(dtype=np.int64)
        require(np.all(vm[1:]>=vm[:-1]) and np.all(tm[1:]>=tm[:-1]),"Temps non triés")
        parts=dict(external=dict(ids=vid,y=vy,times=vm,raw=valraw,platt_cv=valcal),
                   test=dict(ids=tid,y=ty,times=tm,raw=test_raw,platt_cv=test_cal))
        for key,obj in parts.items():
            atomic_dump(dict(obj,signature=run_sig),dest/f"{key}_predictions.pkl")
        rows=assemble("external",vy,valraw,valcal)+assemble("test",ty,test_raw,test_cal)
        table=pd.DataFrame(rows);metrics=[c for c in table.columns if c not in ("partition","model","seed","score")]
        summary=table.groupby(["partition","model","score"],sort=False)[metrics].agg(["mean","std"])
        summary.columns=["_".join(x) for x in summary.columns];summary=summary.reset_index()
        atomic_csv(table,dest/"metrics_by_seed.csv");atomic_csv(summary,dest/"comparison_summary.csv")
        atomic_dump(dict(signature=run_sig,files={n:sha(dest/n) for n in ("external_predictions.pkl","test_predictions.pkl","comparison_summary.csv","metrics_by_seed.csv")}),dest/"completed.pkl")
        print("Comparaison complémentaire terminée. Aucun réentraînement ni choix selon le test.")
        return summary

def get_parts(R):
    O=R/"Results"/"Final_Test_Followup"
    done=joblib.load(O/"completed.pkl");plan=joblib.load(O/"run_manifest.pkl")
    require(done["signature"]==digest(plan),"Résultats complémentaires non figés")
    for name,hs in done["files"].items():check_sha(O/name,hs)
    return O,{part:joblib.load(O/f"{part}_predictions.pkl") for part in ("external","test")}

def make_blocks(times,hours):
    t=np.asarray(times,dtype=np.int64)
    require(t.ndim==1 and len(t)>0 and np.all(t[1:]>=t[:-1]),"Temps non triés")
    _,codes=np.unique((t-t[0])//(3600*hours),return_inverse=True)
    return codes,int(codes.max()+1)

def bootstrap_by_blocks(y,times,preds,hours,B=B,seed=BOOT_SEED):
    from bootstrap_ap import APOrder
    y=np.asarray(y,dtype=np.int64);codes,nblocks=make_blocks(times,hours)
    require(nblocks>=5,"Nombre de blocs insuffisant")
    names=list(preds);orders=[];points=[]
    unit=np.ones(len(y),dtype=np.int64)
    for name in names:
        oo=[APOrder(y,preds[name][s]) for s in SEEDS]
        exact=[average_precision_score(y,preds[name][s]) for s in SEEDS]
        require(np.allclose([q.ap(unit) for q in oo],exact,atol=1e-12,rtol=0),"AP pondérée divergente")
        orders.append(oo);points.append(exact)
    rng=np.random.default_rng(seed);sim=np.empty((B,len(names)));skipped=0;i=0
    while i<B:
        counts=np.bincount(rng.integers(0,nblocks,size=nblocks),minlength=nblocks)
        w=counts[codes]
        pos=int(w[y==1].sum())
        if pos==0 or pos==w.sum():
            skipped+=1
            if skipped>B*10:raise RuntimeError("Trop de tirages dégénérés")
            continue
        sim[i]=[np.mean([q.ap(w) for q in group]) for group in orders]
        i+=1
        if i%100==0:print(f"{hours}h : {i}/{B} tirages",flush=True)
    return names,np.array(points),sim,nblocks,skipped

def run_block_bootstrap():
    from bootstrap_ap import tables
    R=root();O,parts=get_parts(R);out=O/"Block_Bootstrap";out.mkdir(exist_ok=True)
    with acquire_lock(out/"bootstrap.lock"):
        models=[];pairs=[];protocol=[]
        for part,obj in parts.items():
            preds={n:obj["raw"][n] for n in MODELS}
            # Composants calibrés pour comparaison de l'ensemble avec ses composants.
            for name in (TABM,NEW):preds[name+"__platt_cv"]=obj["platt_cv"][name]
            preds[ENSEMBLE]={s:.5*obj["platt_cv"][TABM][s]+.5*obj["platt_cv"][NEW][s] for s in SEEDS}
            for hours in BLOCK_HOURS:
                cache=out/f"{part}_{hours}h.pkl"
                sig=digest(dict(code=sha(Path(__file__)),source=sha(O/f"{part}_predictions.pkl"),
                                hours=hours,B=B,seed=BOOT_SEED))
                if cache.exists():
                    r=joblib.load(cache);require(r["signature"]==sig,"Cache bootstrap divergent");result=r["result"]
                else:
                    print(f"{part} - {hours}h",flush=True)
                    result=bootstrap_by_blocks(obj["y"],obj["times"],preds,hours)
                    atomic_dump(dict(signature=sig,result=result),cache)
                names,points,sims,nblocks,skipped=result
                m,p,_=tables(names,points,sims)
                for frame in (m,p):
                    frame.insert(0,"partition",part);frame.insert(1,"hours",hours)
                models.append(m);pairs.append(p)
                protocol.append(dict(partition=part,hours=hours,blocks=nblocks,replications=B,skipped=skipped,
                                     primary=hours==24,method="paired non-overlapping time blocks, sample all blocks with replacement",
                                     estimand="mean AP across fixed seeds"))
                atomic_csv(pd.DataFrame(sims,columns=names),out/f"draws_{part}_{hours}h.csv")
        a=pd.concat(models,ignore_index=True);b=pd.concat(pairs,ignore_index=True)
        atomic_csv(a,out/"ap_confidence_intervals.csv");atomic_csv(b,out/"paired_comparisons.csv")
        atomic_csv(pd.DataFrame(protocol),out/"protocol.csv")
        focus=b[(b.reference==TABM)&(b.comparison==NEW)]
        atomic_csv(focus,out/"tabm_vs_catboost_full.csv")
        return a,focus

def reliability_points(y, scores, bins=10):
    # Fixed uniform bins, pooled across the five seeds for descriptive reliability.
    y=np.asarray(y,dtype=float);p=np.asarray(scores,dtype=float)
    require(p.ndim==2 and p.shape[1]==len(y),"Dimensions calibration incompatibles")
    a=p.ravel();b=np.tile(y,p.shape[0]);ix=np.minimum((a*bins).astype(int),bins-1)
    count=np.bincount(ix,minlength=bins);s=np.bincount(ix,weights=a,minlength=bins);t=np.bincount(ix,weights=b,minlength=bins)
    return [dict(bin=i,bin_left=i/bins,bin_right=(i+1)/bins,count=int(count[i]),
                 mean_predicted=float(s[i]/count[i]),fraction_positive=float(t[i]/count[i])) for i in range(bins) if count[i]]

def run_calibration_costs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R=root();O,parts=get_parts(R);out=O/"Calibration_Costs";out.mkdir(exist_ok=True)
    rows=[]
    for part, obj in parts.items():
        for mode in ("raw","platt_cv"):
            pred=dict(obj[mode])
            if mode=="platt_cv":pred[ENSEMBLE]={s:.5*pred[TABM][s]+.5*pred[NEW][s] for s in SEEDS}
            for name,ss in pred.items():
                for row in reliability_points(obj["y"],[ss[s] for s in SEEDS]):
                    rows.append(dict(partition=part,score=mode,model=name,**row))
    table=pd.DataFrame(rows);atomic_csv(table,out/"calibration_points.csv")
    for part in parts:
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True)
        for ax,mode in zip(axes,("raw","platt_cv")):
            ax.plot([0,1],[0,1],"--",color="grey",label="Calibration idéale")
            subset=table[(table.partition==part)&(table.score==mode)]
            for name,g in subset.groupby("model",sort=False):
                ax.plot(g.mean_predicted,g.fraction_positive,"o-",ms=3,label=name)
            ax.set(xlabel="Probabilité moyenne prédite",ylabel="Fréquence observée",title=mode, xlim=(0,1),ylim=(0,1))
            ax.grid(alpha=.2);ax.legend(fontsize=7,loc="best")
        fig.suptitle(f"IEEE-CIS — {part} : calibration descriptive, 10 bins fixes")
        fig.tight_layout();fig.savefig(out/f"calibration_{part}.png",dpi=200);plt.close(fig)
    costs=[]
    res=R/"Results"/DATASET
    for name in (TABM,OLD,NEW):
        folder=res/name;tr=pd.read_csv(folder/"training_runs.csv");require(set(tr.seed)==set(SEEDS),"Temps des graines incomplets")
        cv=pd.read_csv(folder/"cv_results.csv");cvfiles=list((folder/"Trials").glob("*/fold_*.pkl"))
        require(len(cvfiles)>=60,"Coûts CV incomplets")
        cvsec=sum(float(joblib.load(f)["seconds"]) for f in cvfiles)
        croot=folder/"Calibration_CV" if name==NEW else res/"Calibration_CV"/name
        calfiles=list(croot.glob("seed_*/fold_*.pkl"));require(len(calfiles)==15,"Coûts calibration incomplets")
        calsec=sum(float(joblib.load(f)["seconds"]) for f in calfiles)
        cp=[folder/str(f) for f in tr.checkpoint]
        require(all(p.is_file() for p in cp),"Checkpoint absent")
        manifest=joblib.load(folder/"run_manifest.pkl")
        dev=manifest.get("device","CPU" if name!=TABM else "non renseigné")
        costs.append(dict(model=name,device=dev,successful_trials=int(cv.state.eq("COMPLETE").sum()),
                          saved_cv_folds=len(cvfiles),cv_saved_seconds=cvsec,
                          training_total_seconds=tr.seconds.sum(),training_mean_seconds=tr.seconds.mean(),
                          training_std_seconds=tr.seconds.std(ddof=1),calibration_fold_seconds=calsec,
                          checkpoint_mean_MiB=np.mean([p.stat().st_size for p in cp])/2**20,
                          total_logged_seconds=cvsec+tr.seconds.sum()+calsec))
    cost=pd.DataFrame(costs);atomic_csv(cost,out/"compute_costs.csv")
    return table,cost
