"""Bootstrap apparié de l'AP moyenne sur 5 graines; aucune lecture du test.
Sources explicites : validation externe IEEE-CIS et ULB Revised.
"""
from pathlib import Path
from itertools import combinations
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SEEDS = [42, 123, 2026, 7, 100]
IEEE = ["TabM_PLE_Full", "CatBoost_Balanced", "TabM_PLE", "TabM_Periodic",
        "TabM_V4", "TabM_V5", "TabM_V6", "TabM_V7", "TabM_V7_Ablation",
        "TabM_V3", "MLP_weighted", "LR_standard", "LR_balanced"]
ULB_MAIN = ["V1","V2","V3","V4","V5","V6","V7","SMOTE_control","MLP",
            "CatBoost","CatBoost_Balanced","LR_standard","LR_balanced","LR_balanced_audit"]

def root():
    candidates = [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent,
                  *Path(__file__).resolve().parents, Path(r"D:\5IIR\Projet capstone")]
    p = next((p for p in candidates if (p/"Results"/"IEEE_CIS").is_dir()
              and (p/"Results"/"Revised").is_dir()), None)
    if p is None:
        raise FileNotFoundError("Ouvrir le notebook dans le projet capstone.")
    return p

def valid_y(y,n,positive):
    y = np.asarray(y)
    assert y.ndim==1 and len(y)==n and np.isin(y,[0,1]).all()
    assert int(y.sum())==positive
    return y.astype(np.int64)

def valid_p(p,n):
    p=np.asarray(p,dtype=np.float64)
    assert p.shape==(n,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p

def read_long(path,model,ids_key,y_key,p_key,ids=None,y=None):
    df=pd.read_csv(path)
    df=df[df["model"].eq(model)]
    assert set(df["seed"].unique())==set(SEEDS), f"Graines manquantes : {model}"
    pred={}
    for seed in SEEDS:
        g=df[df.seed.eq(seed)].set_index(ids_key,verify_integrity=True).sort_index()
        if ids is None:
            ids=g.index.to_numpy()
            y=g[y_key].to_numpy()
        assert np.array_equal(g.index.to_numpy(),ids) and np.array_equal(g[y_key].to_numpy(),y), (model,seed)
        pred[seed]=valid_p(g[p_key].to_numpy(),len(ids))
    return ids,y,pred

def load_ieee(R):
    S=R/"Results"/"IEEE_CIS"
    ids=None;y=None;pred={};sources=[];expected={}
    for name in IEEE:
        folder=S/("LogisticRegression" if name.startswith("LR_") else name)
        path=folder/"validation_predictions.csv"
        if name!="LR_standard" and name!="LR_balanced":
            assert (folder/"completed.pkl").is_file(), f"Experience non terminee : {name}"
        ids,y,pred[name]=read_long(path,name,"transaction_id","y_true","proba",ids,y)
        meta=pd.read_csv(folder/"comparison_summary.csv")
        r=meta[meta.model.eq(name)]
        assert len(r)==1
        expected[name]=float(r.iloc[0].AP_external)
        sources.append(dict(model=name,source=str(path),alignment="transaction_id + labels"))
    y=valid_y(y,88581,3042)
    # Verifier aussi la correspondance avec les AP effectivement publiees.
    for name,pdct in pred.items():
        ap=np.mean([average_precision_score(y,p) for p in pdct.values()])
        assert np.isclose(ap,expected[name],atol=1e-8,rtol=0), (name,ap,expected[name])
    return y,pred,sources

def read_wide(path,names,y=None):
    d=pd.read_csv(path)
    q=valid_y(d["y"].to_numpy(),42558,55)
    if y is not None:
        assert np.array_equal(q,y), f"Labels/ordre incompatibles : {path}"
    o={}
    for name in names:
        o[name]={s:valid_p(d[f"{name}__{s}"].to_numpy(),len(q)) for s in SEEDS}
    return q,o

def verify_anchor(a,b,name):
    for s in SEEDS:
        assert np.allclose(a[s],b[s],rtol=0,atol=1e-7), f"Ancre incompatible : {name}, seed {s}"

def load_ulb(R):
    S=R/"Results"/"Revised"
    a=S/"Calibration_Complete"/"validation_predictions.csv"
    y,pred=read_wide(a,ULB_MAIN)
    sources=[dict(model=n,source=str(a),alignment="meme table, ordre des lignes + labels") for n in ULB_MAIN]
    b=S/"TabM_Embeddings"/"Calibration"/"validation_predictions.csv"
    _,more=read_wide(b,["V4","V5","TabM_PLE","TabM_Periodic"],y)
    # Les deux tables wide ont ete generees avec les memes lignes de validation
    # dans le notebook historique; verifier V4/V5 comme ancres supplementaires.
    for n in ["V4","V5"]:
        verify_anchor(pred[n],more[n],n)
    for n in ["TabM_PLE","TabM_Periodic"]:
        pred[n]=more[n]
        sources.append(dict(model=n,source=str(b),alignment="ordre + labels + ancres V4/V5"))
    c=S/"Contribution"/"V7_Ablation"/"validation_predictions.csv"
    if c.exists():
        rows=np.arange(len(y))
        _,_,v7=read_long(c,"V7","row","y","prob",rows,y)
        verify_anchor(pred["V7"],v7,"V7")
        _,_,pred["V7_Ablation"]=read_long(c,"V7_Ablation","row","y","prob",rows,y)
        sources.append(dict(model="V7_Ablation",source=str(c),alignment="row + labels + ancre V7"))
    else:
        print("ATTENTION : CSV V7_Ablation ULB absent; comparaison de cette variante non disponible.",flush=True)
    print("ULB : pas d'identifiants transaction uniques dans les tables wide ; ordre et ancres verifies.",flush=True)
    return y,pred,sources

class APOrder:
    """Exactement l'AP sklearn (groupes de scores egaux), avec poids entiers bootstrap."""
    def __init__(self,y,p):
        self.order=np.argsort(-p,kind="stable")
        z=p[self.order]
        ends=np.r_[np.flatnonzero(z[1:]!=z[:-1]),len(z)-1]
        pos=np.flatnonzero(y[self.order]==1)
        if len(pos)==0:
            raise ValueError("Classe positive absente.")
        g=np.searchsorted(ends,pos,side="left")
        start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
        self.pos_rows=self.order[pos]
        self.starts=start
        self.end=ends[g[start]]
    def ap(self,w):
        # Total pondere a la fin de chaque groupe contenant une fraude.
        total=np.cumsum(w[self.order],dtype=np.int64)[self.end]
        inc=np.add.reduceat(w[self.pos_rows],self.starts)
        tp=np.cumsum(inc,dtype=np.int64)
        if tp[-1]==0:
            raise ValueError("Tirage sans fraude.")
        prec=np.divide(tp,total,out=np.zeros(len(total),dtype=float),where=total>0)
        return float(np.dot(inc,prec)/tp[-1])

def bootstrap(y,pred,B=1000,seed=42):
    names=list(pred)
    n=len(y)
    weights=np.ones(n,dtype=np.int64)
    cache=[];groups=[];points=[]
    for name in names:
        ix=[];seed_points=[]
        # Reutiliser l'ordre lorsque plusieurs graines sont strictement identiques.
        for s in SEEDS:
            p=pred[name][s]
            found=next((i for i,(old,_) in enumerate(cache) if np.array_equal(p,old)),None)
            if found is None:
                order=APOrder(y,p)
                found=len(cache)
                cache.append((p,order))
            ix.append(found)
            exact=average_precision_score(y,p)
            assert np.isclose(cache[found][1].ap(weights),exact,atol=1e-12,rtol=0)
            seed_points.append(exact)
        groups.append(ix);points.append(seed_points)
    groups=np.array(groups,dtype=int);points=np.array(points)
    rng=np.random.default_rng(seed)
    sims=np.empty((B,len(names)))
    b=0;skipped=0;start=time.perf_counter()
    while b<B:
        w=np.bincount(rng.integers(0,n,size=n),minlength=n)
        pos=int(w[y==1].sum())
        if pos==0 or pos==n:
            skipped+=1
            continue
        a=np.array([order.ap(w) for _,order in cache])
        sims[b]=a[groups].mean(axis=1)
        b+=1
        if b%50==0 or b==B:
            print(f"Bootstrap {b}/{B} | {time.perf_counter()-start:.1f}s",flush=True)
    print("Tirages degeneres ecartes :",skipped,flush=True)
    return names,points,sims,skipped

def tables(names,points,sims):
    means=points.mean(axis=1)
    intervals=np.quantile(sims,[.025,.975],axis=0)
    models=pd.DataFrame(dict(model=names,AP_mean=means,AP_std_seed=points.std(axis=1,ddof=1),
                             CI_low=intervals[0],CI_high=intervals[1],replications=len(sims)))
    models=models.sort_values("AP_mean",ascending=False).reset_index(drop=True)
    seed_table=pd.DataFrame(points,index=names,columns=[str(s) for s in SEEDS]).rename_axis("model").reset_index()
    rows=[]
    for i,j in combinations(range(len(names)),2):
        d=sims[:,i]-sims[:,j]
        lo,hi=np.quantile(d,[.025,.975])
        rows.append(dict(reference=names[i],comparison=names[j],
                         delta_AP=means[i]-means[j],CI_low=lo,CI_high=hi,
                         includes_zero=bool(lo<=0<=hi),replications=len(sims)))
    return models,pd.DataFrame(rows),seed_table

def plot_results(models,path,title):
    import matplotlib.pyplot as plt
    d=models.sort_values("AP_mean",ascending=True)
    y=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(9, max(4,0.42*len(d)+1.6)))
    ax.hlines(y,100*d.CI_low,100*d.CI_high,color="#667d98",lw=2)
    ax.scatter(100*d.AP_mean,y,color="#174f80",zorder=3,s=35)
    ax.set_yticks(y,d.model)
    ax.set_xlabel("AP moyenne (%) — IC bootstrap à 95 %")
    ax.grid(axis="x",alpha=.25)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path,dpi=220,bbox_inches="tight")
    plt.close(fig)

def run_dataset(R,dataset,B=1000,seed=42):
    if dataset=="IEEE_CIS":
        y,pred,sources=load_ieee(R)
        planned=[("TabM_PLE_Full","CatBoost_Balanced"),("TabM_PLE_Full","TabM_PLE"),
                 ("TabM_V7","TabM_V7_Ablation")]
    elif dataset=="ULB_Revised":
        y,pred,sources=load_ulb(R)
        planned=[("V4","LR_standard"),("V5","LR_standard"),("TabM_PLE","LR_standard"),
                 ("TabM_PLE","V5"),("V7","V7_Ablation")]
    else:
        raise ValueError(dataset)
    O=R/"Results"/"Bootstrap_External"/dataset
    O.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(sources).to_csv(O/"prediction_sources.csv",index=False)
    print(dataset,"|",len(y),"transactions |",int(y.sum()),"fraudes |",len(pred),"modeles",flush=True)
    names,points,sims,skipped=bootstrap(y,pred,B,seed)
    models,pairs,seeds=tables(names,points,sims)
    models.to_csv(O/"ap_confidence_intervals.csv",index=False)
    pairs.to_csv(O/"paired_comparisons_all.csv",index=False)
    seeds.to_csv(O/"ap_by_seed.csv",index=False)
    pd.DataFrame(sims,columns=names).to_csv(O/"bootstrap_draws.csv",index=False)
    selected=[]
    for a,b in planned:
        if a not in names or b not in names:
            continue
        i,j=names.index(a),names.index(b)
        lo,hi=np.quantile(sims[:,i]-sims[:,j],[.025,.975])
        selected.append(dict(reference=a,comparison=b,delta_AP=points[i].mean()-points[j].mean(),
                             CI_low=lo,CI_high=hi,includes_zero=bool(lo<=0<=hi),replications=B))
    primary=pd.DataFrame(selected)
    primary.to_csv(O/"paired_comparisons_focus.csv",index=False)
    plot_results(models,O/"ap_confidence_intervals.png",dataset.replace("_"," — "))
    pd.DataFrame([dict(dataset=dataset,transactions=len(y),frauds=int(y.sum()),
                      models=len(names),replications=B,random_seed=seed,
                      skipped_degenerate=skipped,bootstrap="paired_transaction_nonparametric",
                      metric="mean of seed-specific AP",sample="external_validation_only")]).to_csv(O/"protocol.csv",index=False)
    print("Resultats :",O,flush=True)
    return models,primary,O
