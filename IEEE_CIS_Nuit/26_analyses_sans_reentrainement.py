# -*- coding: utf-8 -*-
"""Compléments demandés par Mme Ouedrhiri. Lecture des caches, jamais d'entraînement
des détecteurs ni d'Optuna. Aucun écrasement des résultats historiques.
Usage : python -X utf8 26_analyses_sans_reentrainement.py --stage quick
        python -X utf8 26_analyses_sans_reentrainement.py --stage final
"""
import argparse, hashlib, json, math, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [42, 123, 2026, 7, 100]
T = "TabM_PLE_Full"
C = "CatBoost_Balanced_Full"
E = "Ensemble_TabM_CatBoost_Full"
MODELS = [T, C, "CatBoost_Balanced", "MLP_weighted", "LR_standard"]
NAMES = {T:"TabM PLE Full", C:"CatBoost Full", "CatBoost_Balanced":"CatBoost équilibré initial",
         "MLP_weighted":"MLP pondéré", "LR_standard":"Régression logistique", E:"Ensemble TabM + CatBoost"}
COLORS = {T:"#0072B2", C:"#E69F00", "CatBoost_Balanced":"#009E73",
          "MLP_weighted":"#D55E00", "LR_standard":"#7856A6", E:"#8C564B"}

def check(ok, msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024), b""): h.update(b)
    return h.hexdigest()

def root(override):
    candidates=[Path(override)] if override else [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent, *Path(__file__).resolve().parents, Path(r"D:\5IIR\Projet capstone")]
    return next((p for p in candidates if (p/"Results/Final_Test_Followup/completed.pkl").is_file()),None)

def save(df,path):
    df.to_csv(path,index=False,encoding="utf-8-sig")
    print("Enregistré :",path.name,flush=True)
    return df

def valid_vector(p,n):
    p=np.asarray(p,dtype=np.float64)
    check(p.shape==(n,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Scores invalides")
    return p

def load_parts(root):
    src=root/"Results/Final_Test_Followup"
    done=joblib.load(src/"completed.pkl")
    for f,s in done["files"].items():
        check(sha(src/f)==s, "Empreinte différente : "+f)
    parts={}
    for part,expected in [("external",(88581,3042)),("test",(88581,3083))]:
        obj=joblib.load(src/f"{part}_predictions.pkl")
        check(obj["signature"]==done["signature"],"Signature des prédictions différente")
        y=np.asarray(obj["y"],dtype=np.int64);ids=np.asarray(obj["ids"]);ts=np.asarray(obj["times"],dtype=np.int64)
        check((len(y),int(y.sum()))==expected and np.isin(y,[0,1]).all() and
              len(np.unique(ids))==len(y)==len(ts) and np.all(ts[1:]>=ts[:-1]),"Partition différente du test/validation figés")
        for mode in ("raw","platt_cv"):
            for m in MODELS:
                check(set(obj[mode][m])==set(SEEDS),"Graines différentes")
                obj[mode][m]={s:valid_vector(obj[mode][m][s],len(y)) for s in SEEDS}
        obj["platt_cv"][E]={s:.5*(obj["platt_cv"][T][s]+obj["platt_cv"][C][s]) for s in SEEDS}
        obj.update(y=y,ids=ids,times=ts);parts[part]=obj
    return src,parts

def scores(y, pred):
    return np.array([average_precision_score(y,pred[s]) for s in SEEDS])

def best_rec(y,p):
    fpr,tpr,thr=roc_curve(y,p,drop_intermediate=False)
    # FPR <= 1 %, aucune interpolation. Le seuil le moins élevé admissible.
    i=np.flatnonzero(fpr<=.01+1e-12)[-1]
    return float(tpr[i]),float(fpr[i]),float(thr[i])

def ap_audit(R,parts,out):
    rows=[]
    for part,obj in parts.items():
        for mode in ("raw","platt_cv"):
            for m in obj[mode]:
                if m not in NAMES:continue
                a=scores(obj["y"],obj[mode][m])
                rows.append(dict(partition=part,model=m,nom=NAMES[m],score=mode,AP_mean=a.mean(),AP_std=a.std(ddof=1)))
    audit=save(pd.DataFrame(rows),out/"audit_ap_brute_calibree.csv")
    old=pd.read_csv(R/"Results/Final_Test_Followup/comparison_summary.csv")
    merged=audit.merge(old[["partition","model","score","AP_mean"]],on=["partition","model","score"],suffixes=("","_source"),validate="one_to_one")
    check(len(merged)==len(audit) and np.allclose(merged.AP_mean,merged.AP_mean_source,atol=1e-10,rtol=0),"AP sauvegardée non reproduite")
    cv={}
    for m in MODELS:
        folder="LogisticRegression" if m.startswith("LR_") else m
        d=pd.read_csv(R/"Results/IEEE_CIS"/folder/"comparison_summary.csv")
        cv[m]=float(d.loc[d.model.eq(m),"AP_CV"].iloc[0])
    ci=pd.read_csv(R/"Results/Final_Test_Followup/Block_Bootstrap/ap_confidence_intervals.csv")
    ci=ci[(ci.partition=="test")&(ci.hours.astype(int)==24)]
    rows=[]
    for m in [T,C,"MLP_weighted","LR_standard",E]:
        mode="platt_cv" if m==E else "raw"
        ext=audit[(audit.model==m)&(audit.partition=="external")&(audit.score==mode)].iloc[0]
        test=audit[(audit.model==m)&(audit.partition=="test")&(audit.score==mode)].iloc[0]
        z=ci[ci.model.eq(m)].iloc[0]
        rec=np.mean([best_rec(parts["test"]["y"],parts["test"]["platt_cv"][m][s])[0] for s in SEEDS])
        rows.append(dict(model=m,nom=NAMES[m],AP_CV=cv.get(m,np.nan),AP_external=ext.AP_mean,AP_test=test.AP_mean,
                         CI_low_24h=z.CI_low,CI_high_24h=z.CI_high,recall_FPR1pct=rec,score=mode))
    main=save(pd.DataFrame(rows),out/"tableau_principal_presentation.csv")
    print(main.drop(columns=["model","score"]).round(5).to_string(index=False),flush=True)
    lr=audit[(audit.model=="LR_standard")&(audit.partition=="external")]
    print("LR externe :",lr[["score","AP_mean"]].to_string(index=False),flush=True)

def weekly(parts,out):
    rows=[];o=parts["test"];y=o["y"];ts=o["times"]
    week=(ts-ts[0])//(7*86400)
    for k in np.unique(week):
        mask=week==k;yy=y[mask]
        for m in (T,C):
            for s in SEEDS:
                ap=float(average_precision_score(yy,o["raw"][m][s][mask])) if len(np.unique(yy))==2 else np.nan
                rows.append(dict(semaine=int(k+1),seed=s,model=m,nom=NAMES[m],transactions=len(yy),fraudes=int(yy.sum()),
                                 taux_fraude=yy.mean(),debut_DT=int(ts[mask][0]),fin_DT=int(ts[mask][-1]),
                                 couverture_jours=(ts[mask][-1]-ts[mask][0])/86400,AP=ap))
    detail=save(pd.DataFrame(rows),out/"ap_semaine_graines.csv")
    summ=detail.groupby(["semaine","model","nom"],sort=False).agg(transactions=("transactions","first"),fraudes=("fraudes","first"),
         taux_fraude=("taux_fraude","first"),couverture_jours=("couverture_jours","first"),AP_mean=("AP","mean"),AP_std=("AP","std")).reset_index()
    wide=summ.pivot(index="semaine",columns="model",values="AP_mean")
    wide["delta_TabM_moins_CatBoost"]=wide[T]-wide[C]
    save(summ,out/"ap_semaine.csv");save(wide.reset_index(),out/"ap_semaine_ecarts.csv")
    fig,ax=plt.subplots(figsize=(8.6,4.6))
    for m in (T,C):
        q=summ[summ.model.eq(m)]
        ax.plot(q.semaine,100*q.AP_mean,"o-",lw=2.3,color=COLORS[m],label=NAMES[m])
    ax.set(xlabel="Semaine depuis le début du test figé",ylabel="AP moyenne (%)",
           title="IEEE-CIS — évolution hebdomadaire de l’AP sur le test")
    ax.set_xticks(sorted(summ.semaine.unique()));ax.grid(alpha=.2);ax.legend()
    fig.text(.5,.01,"Moyenne des 5 graines ; dernière semaine possiblement incomplète. Prévalence et effectifs dans le CSV.",ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(out/"ap_par_semaine_test.png",dpi=220);plt.close(fig)

def complementarity(parts,out):
    rows=[]
    for part,o in parts.items():
        y=o["y"];fraud=y==1
        for s in SEEDS:
            a=o["platt_cv"][T][s];b=o["platt_cv"][C][s]
            ra,fa,ta=best_rec(y,a);rb,fb,tb=best_rec(y,b)
            aa=(a>=ta)&fraud;bb=(b>=tb)&fraud
            rho=float(spearmanr(o["raw"][T][s],o["raw"][C][s]).statistic)
            rows.append(dict(partition=part,seed=s,Spearman_brut=rho,Spearman_calibre=float(spearmanr(a,b).statistic),
                         fraudes=int(fraud.sum()),deux=int((aa&bb).sum()),TabM_seul=int((aa&~bb).sum()),
                         CatBoost_seul=int((bb&~aa).sum()),aucun=int((fraud&~aa&~bb).sum()),
                         rappel_TabM=ra,rappel_CatBoost=rb,FPR_TabM=fa,FPR_CatBoost=fb,
                         union_fraudes_part=(aa|bb).sum()/fraud.sum()))
    d=save(pd.DataFrame(rows),out/"complementarite_par_graine.csv")
    summary=d.drop(columns="seed").groupby("partition").mean(numeric_only=True).reset_index()
    save(summary,out/"complementarite_resume.csv")
    print(summary.round(4).to_string(index=False),flush=True)

class Ordered:
    """Tri réalisé une fois ; pondération par multiplicité de bloc/groupe.
    Les égalités de scores sont traitées ensemble, comme sklearn."""
    def __init__(self,y,p):
        self.order=np.argsort(-p,kind="stable")
        self.y=y[self.order].astype(float)
        v=p[self.order]
        self.end=np.r_[np.flatnonzero(v[:-1]!=v[1:]),len(v)-1]
    def evaluate(self,w):
        z=w[self.order]
        tp=np.cumsum(z*self.y)[self.end]
        n=np.cumsum(z)[self.end];fp=n-tp
        P=tp[-1];N=fp[-1]
        if P<=0 or N<=0:return np.nan,np.nan
        increments=np.diff(np.r_[0.,tp])
        ap=np.sum(increments*np.divide(tp,n,out=np.zeros_like(tp),where=n>0))/P
        j=np.searchsorted(fp,.01*N+1e-12*N,side="right")-1
        return ap,(tp[j]/P if j>=0 else 0.)

def bootstrap(obj,codes,out,prefix,draws,do_ap=True):
    y=obj["y"];ng=int(codes.max()+1)
    check(ng>=5,"Nombre de groupes/blocs insuffisant")
    names=[T,C,E];preds=obj["platt_cv"]
    orders={m:[Ordered(y,preds[m][s]) for s in SEEDS] for m in names}
    point={}
    for m in names:
        vals=np.asarray([q.evaluate(np.ones(len(y))) for q in orders[m]])
        check(np.allclose(vals[:,0],scores(y,preds[m]),rtol=0,atol=1e-12),"AP pondérée non conforme")
        check(np.allclose(vals[:,1],[best_rec(y,preds[m][s])[0] for s in SEEDS],atol=1e-12,rtol=0),"Rappel pondéré non conforme")
        point[m]=vals.mean(axis=0)
    rng=np.random.default_rng(42)
    result=np.empty((draws,len(names),2));i=0;bad=0
    while i<draws:
        counts=np.bincount(rng.integers(0,ng,ng),minlength=ng)
        w=counts[codes].astype(float)
        if w[y==1].sum()==0 or w[y==0].sum()==0:
            bad+=1;check(bad<=draws*10,"Trop de réplications dégénérées");continue
        for j,m in enumerate(names):
            result[i,j]=np.mean([q.evaluate(w) for q in orders[m]],axis=0)
        i+=1
        if i%100==0 or i==draws:print(f"{prefix} : {i}/{draws}",flush=True)
    rows=[];pairs=[]
    for k,metric in enumerate(("AP","recall_FPR1pct")):
        if not do_ap and metric=="AP":continue
        for j,m in enumerate(names):
            lo,hi=np.quantile(result[:,j,k],[.025,.975])
            rows.append(dict(metric=metric,model=m,nom=NAMES[m],estimate=point[m][k],CI_low=lo,CI_high=hi,
                             replications=draws,groups=ng,skipped=bad))
        for i,j in ((0,1),(2,0),(2,1)):
            lo,hi=np.quantile(result[:,i,k]-result[:,j,k],[.025,.975])
            pairs.append(dict(metric=metric,reference=names[i],comparison=names[j],delta=point[names[i]][k]-point[names[j]][k],
                              CI_low=lo,CI_high=hi,includes_zero=lo<=0<=hi,replications=draws,groups=ng))
    save(pd.DataFrame(rows),out/(prefix+"_IC.csv"));save(pd.DataFrame(pairs),out/(prefix+"_comparaisons.csv"))
    print(pd.DataFrame(rows).round(5).to_string(index=False),flush=True)
    print(pd.DataFrame(pairs).round(5).to_string(index=False),flush=True)

def time_blocks(parts,out,draws):
    o=parts["test"];t=o["times"]
    _,codes=np.unique((t-t[0])//86400,return_inverse=True)
    bootstrap(o,codes,out,"rappel_bootstrap_blocs_24h_test",draws,False)

def fold_ensemble(R,out):
    # Read existing fold predictions; the only fits are tiny 1-D Platt regressions.
    # LOFO uses both other folds (including future fold(s)); diagnostic, not temporal deployment.
    # Forward calibration uses strictly previous OOF folds, so fold 1 is unavailable.
    res=R/"Results/IEEE_CIS"
    folders={T:res/"Calibration_CV"/T,C:res/C/"Calibration_CV"}
    rows=[]
    for seed in SEEDS:
        cache={}
        for m,base in folders.items():
            dest=base/f"seed_{seed}"
            cal=joblib.load(dest/"calibration.pkl")
            cache[m]=[]
            for fold in (1,2,3):
                r=joblib.load(dest/f"fold_{fold}.pkl")
                check(r["signature"]==cal["signature"],"Signature OOF différente")
                y=np.asarray(r["y"],dtype=int);idx=np.asarray(r["indices"])
                check(len(idx)==len(np.unique(idx))==len(y) and np.isin(y,[0,1]).all(),"OOF invalide")
                cache[m].append((idx,y,valid_vector(r["p"],len(y))))
        for f in range(3):
            ia,y,a=cache[T][f];ib,yb,b=cache[C][f]
            check(np.array_equal(ia,ib) and np.array_equal(y,yb),"Alignement OOF divergent")
            for scheme,train in [("LOFO_diagnostic",[j for j in range(3) if j!=f]),("temporel_passes",list(range(f)))]:
                if not train:continue
                pp=[]
                for m,p in [(T,a),(C,b)]:
                    yt=np.concatenate([cache[m][j][1] for j in train]);pt=np.concatenate([cache[m][j][2] for j in train])
                    eps=1e-7
                    with threadpool_limits(limits=4):
                        cal=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000).fit(logit(np.clip(pt,eps,1-eps)).reshape(-1,1),yt)
                        pp.append(cal.predict_proba(logit(np.clip(p,eps,1-eps)).reshape(-1,1))[:,1])
                for m,p in [(T,pp[0]),(C,pp[1]),(E,.5*(pp[0]+pp[1]))]:
                    rows.append(dict(protocole=scheme,fold=f+1,seed=seed,model=m,nom=NAMES[m],transactions=len(y),fraudes=int(y.sum()),
                                     AP=average_precision_score(y,p),folds_calibration="+".join(str(j+1) for j in train)))
    d=save(pd.DataFrame(rows),out/"ensemble_cv_par_graine.csv")
    q=d.groupby(["protocole","fold","model","nom"],sort=False).AP.agg(["mean","std"]).reset_index()
    save(q,out/"ensemble_cv_par_fold.csv")
    print(q.round(5).to_string(index=False),flush=True)

def calibration_rows(y,ss,mode):
    # Equal-frequency bins: quantile boundaries unique; identical scores never split.
    p=np.concatenate([ss[s] for s in SEEDS]); yy=np.tile(y,len(SEEDS))
    edges=np.linspace(0,1,11) if mode=="fixes" else np.unique(np.quantile(p,np.linspace(0,1,11)))
    if len(edges)<2:edges=np.array([0.,1.])
    ids=np.searchsorted(edges[1:-1],p,side="right")
    z=[]
    for k in np.unique(ids):
        m=ids==k
        z.append(dict(bin=int(k+1),n=int(m.sum()),mean_pred=float(p[m].mean()),freq_fraude=float(yy[m].mean()),borne_basse=float(edges[k]),borne_haute=float(edges[k+1])))
    return z

def calibration_figures(parts,out):
    rows=[];ece=[]
    for part,o in parts.items():
        for typ in ("fixes","quantiles"):
            fig,axes=plt.subplots(1,2,figsize=(13,5.6),sharex=True,sharey=True)
            for ax,mode in zip(axes,("raw","platt_cv")):
                ax.plot([0,1],[0,1],"--",color="grey",label="Calibration idéale")
                for m,ss in o[mode].items():
                    if m not in NAMES:continue
                    data=calibration_rows(o["y"],ss,typ)
                    tab=pd.DataFrame(data)
                    err=float((tab.n*(tab.mean_pred-tab.freq_fraude).abs()).sum()/tab.n.sum())
                    ece.append(dict(partition=part,bins=typ,score=mode,model=m,nom=NAMES[m],ECE=err,nb_intervalles=len(tab),part_premier=tab.n.iloc[0]/tab.n.sum()))
                    rows.extend(dict(partition=part,bins=typ,score=mode,model=m,nom=NAMES[m],**r) for r in data)
                    ax.plot(tab.mean_pred,tab.freq_fraude,"o-",ms=3.5,color=COLORS[m],label=NAMES[m])
                ax.set(xlabel="Probabilité moyenne prédite",ylabel="Fréquence observée",title="Scores bruts" if mode=="raw" else "Scores calibrés (Platt-CV)",xlim=(0,1),ylim=(0,1))
                ax.grid(alpha=.2)
            handles,labels=axes[1].get_legend_handles_labels()
            fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=9,bbox_to_anchor=(.5,.055))
            label="validation externe" if part=="external" else "test figé"
            qualifier="10 intervalles fixes" if typ=="fixes" else "jusqu’à 10 intervalles par quantiles"
            fig.suptitle(f"IEEE-CIS — {label} : calibration ({qualifier})")
            fig.text(.5,.018,"L’ensemble est uniquement dans le panneau calibré : moyenne des deux probabilités Platt-CV.",ha="center",fontsize=9)
            fig.tight_layout(rect=[0,.14,1,.94]);fig.savefig(out/f"calibration_{part}_{typ}_FR.png",dpi=220);plt.close(fig)
    save(pd.DataFrame(rows),out/"calibration_points.csv")
    save(pd.DataFrame(ece),out/"ece_quantiles_et_fixes.csv")

def client_groups(R,parts,out,draws):
    o=parts["test"];d=R/"Preprocessing/IEEE_CIS/test_final_raw.pkl"
    raw=joblib.load(d)["data"]
    check(np.array_equal(raw.TransactionID.to_numpy(),o["ids"]) and np.array_equal(raw.isFraud.to_numpy(),o["y"]) and np.array_equal(raw.TransactionDT.to_numpy(),o["times"]),"Test brut et prédictions incompatibles")
    check({"card1","addr1"}.issubset(raw.columns),"card1 ou addr1 absent")
    # Pas de groupe artificiel réunissant toutes les adresses manquantes.
    present=raw[["card1","addr1"]].notna().all(axis=1).to_numpy()
    keys=[("proxy",str(c),str(a)) if ok else ("manquant",str(i),"") for c,a,ok,i in zip(raw.card1,raw.addr1,present,o["ids"])]
    codes=pd.factorize(pd.MultiIndex.from_tuples(keys),sort=False)[0]
    sizes=np.bincount(codes)
    save(pd.DataFrame([dict(transactions=len(codes),fraudes=int(o["y"].sum()),groupes=len(sizes),transactions_proxy_complet=int(present.sum()),
                            transactions_manquantes_singletons=int((~present).sum()),taille_max=int(sizes.max()),groupes_singleton=int((sizes==1).sum()))]),out/"protocole_groupes_clients.csv")
    bootstrap(o,codes,out,"bootstrap_groupes_card1_addr1_test",draws,True)

def latency(R,out):
    # Inference only, same CPU, 4 threads, batches of 512; inputs prepared before timing.
    sys.path.insert(0,str(R/"IEEE_CIS_Nuit"))
    import torch, ieee_common as legacy, ieee_common_v2 as common
    from catboost import CatBoostClassifier, Pool
    torch.set_num_threads(4)
    base=joblib.load(R/"Preprocessing/IEEE_CIS/data_no_smote.pkl")
    n=min(4096,len(base["y_val"]));n=(n//512)*512
    check(n>=512,"Échantillon de latence insuffisant")
    rng=np.random.default_rng(42);idx=np.sort(rng.choice(len(base["y_val"]),n,replace=False))
    d=dict(X_eval=base["X_val"][idx],X_eval_cat=base["X_val_cat"][idx],y_eval=base["y_val"][idx],
           X_train=np.empty((0,base["X_val"].shape[1]),dtype=np.float32),
           feature_names_num=base["feature_names_num"],feature_names_cat=base["feature_names_cat"],cat_cardinalities=base["cat_cardinalities"])
    x=torch.from_numpy(np.asarray(d["X_eval"],dtype=np.float32).copy());c=torch.from_numpy(np.asarray(d["X_eval_cat"],dtype=np.int64).copy())
    frame=legacy.cat_frame(d,"eval")
    pools=[Pool(frame.iloc[i:i+512],cat_features=d["feature_names_cat"][:6]) for i in range(0,n,512)]
    rows=[]
    with threadpool_limits(limits=4),torch.inference_mode():
        for m in (T,C):
            folder=R/"Results/IEEE_CIS"/m
            tr=pd.read_csv(folder/"training_runs.csv")
            for seed in SEEDS:
                ckname=tr.loc[tr.seed.eq(seed),"checkpoint"].iloc[0]
                path=folder/str(ckname)
                if m==T:
                    ck=legacy.read_pt(path)
                    model=common.make_neural(T,ck["config"]["params"],d,ck["bins"],"cpu")
                    model.load_state_dict(ck["model"],strict=True);model.eval()
                    def call():
                        return np.concatenate([model(x_num=x[i:i+512],x_cat=c[i:i+512]).sigmoid().mean(dim=1).reshape(-1).numpy() for i in range(0,n,512)])
                else:
                    model=CatBoostClassifier();model.load_model(str(path))
                    def call():
                        return np.concatenate([model.predict_proba(p,thread_count=4)[:,1] for p in pools])
                for _ in range(2):valid_vector(call(),n)
                for rep in range(5):
                    t=time.perf_counter();q=call();elapsed=time.perf_counter()-t;valid_vector(q,n)
                    rows.append(dict(model=m,nom=NAMES[m],seed=seed,repetition=rep+1,device="CPU",threads=4,batch=512,n=n,seconds=elapsed,
                                     ms_par_512=1000*elapsed/(n/512),ms_par_transaction=1000*elapsed/n,transactions_par_s=n/elapsed))
                print("Latence CPU :",m,seed,flush=True)
                del model
    a=save(pd.DataFrame(rows),out/"latence_cpu_mesures.csv")
    save(a.groupby(["model","nom"]).agg(mediane_ms_batch=("ms_par_512","median"),mediane_ms_transaction=("ms_par_transaction","median"),mediane_transactions_s=("transactions_par_s","median"),mesures=("seconds","size")).reset_index(),out/"latence_cpu_resume.csv")
    (out/"latence_protocole.txt").write_text(f"CPU : {platform.processor()} / {platform.machine()}\nOS : {platform.platform()}\n"
    "4 threads, 512 transactions par batch, 4096 au maximum issues de la même validation externe, 2 échauffements et 5 passages par graine. "
    "Mesure sur entrées déjà transformées (Pool/tensors préparés), inclut sortie probabilités et boucles, exclut chargement, prétraitement et Platt. Aucun entraînement.\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=None);p.add_argument("--stage",choices=["quick","final","group","latency","all"],default="quick")
    p.add_argument("--draws",type=int,default=1000,help="1000 pour résultats à communiquer (moins uniquement pour diagnostic)")
    args=p.parse_args();check(args.draws>=10,"Tirages insuffisants")
    R=root(args.root);check(R is not None,"Projet introuvable : lancer depuis D:\\5IIR\\Projet capstone")
    out=R/"Results/Followup_Samedi";out.mkdir(parents=True,exist_ok=True)
    src,parts=load_parts(R)
    print("Projet :",R,"\nSortie :",out,"\nAucun détecteur ne sera réentraîné.",flush=True)
    stages=[]
    if args.stage in ("quick","all"):
        stages += [("1. Vérification AP et tableau",lambda:ap_audit(R,parts,out)),
                   ("2. AP par semaine",lambda:weekly(parts,out)),
                   ("3. Complémentarité",lambda:complementarity(parts,out)),
                   ("4. Calibration et ECE",lambda:calibration_figures(parts,out)),
                   ("5. Ensemble sur OOF",lambda:fold_ensemble(R,out)),
                   ("6. IC rappel FPR 1 %",lambda:time_blocks(parts,out,args.draws))]
    if args.stage in ("final","group","all"):stages.append(("7. Bootstrap groupé client-proxy",lambda:client_groups(R,parts,out,args.draws)))
    if args.stage in ("final","latency","all"):stages.append(("8. Latence CPU équitable",lambda:latency(R,out)))
    status=[]
    for name,run in stages:
        print("\n====",name,"====",flush=True);t=time.perf_counter()
        try:run();status.append(dict(etape=name,statut="OK",seconds=time.perf_counter()-t,detail=""))
        except (FileNotFoundError,ModuleNotFoundError) as e:
            status.append(dict(etape=name,statut="NON_REALISE",seconds=time.perf_counter()-t,detail=str(e)));print("À résoudre :",e,flush=True)
        except Exception as e:
            status.append(dict(etape=name,statut="ERREUR",seconds=time.perf_counter()-t,detail=repr(e)));print("Erreur :",repr(e),flush=True)
        save(pd.DataFrame(status),out/f"progression_{args.stage}.csv")
    print("\n=== BILAN ===\n",pd.DataFrame(status).to_string(index=False),flush=True)
    (out/f"protocole_{args.stage}.txt").write_text("Prédictions figées vérifiées par SHA256. Pas d'Optuna, pas d'entraînement de détecteur.\n"
       f"Tirages bootstrap : {args.draws}, générateur 42. Bootstrap apparié sur groupes/blocs, rappel ROC empirique FPR <= 1 % recalculé dans chaque tirage.\n"
       "Ensemble 50/50 par graine des scores calibrés. OOF LOFO descriptif : calibrateurs 1D sur les deux autres folds, possible usage de périodes ultérieures. "
       "OOF temporel : calibrateurs sur les folds antérieurs seulement, indisponible au fold 1. Configurations déjà sélectionnées sur CV, pas une preuve indépendante.\n"
       "Groupes card1+addr1 = proxy client, pas identifiant réel ; valeurs manquantes groupées individuellement. ECE descriptif sur 5 graines regroupées, sans IC.\n",encoding="utf-8")
    if any(r["statut"]!="OK" for r in status):sys.exit(1)

if __name__=="__main__":main()
