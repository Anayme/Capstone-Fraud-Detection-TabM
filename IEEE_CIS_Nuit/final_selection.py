"""Selection figee par famille : uniquement l'AP de la CV temporelle historique.
Aucun acces aux fichiers de donnees du test, aucun entrainement.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import tempfile
import joblib
import pandas as pd

SEEDS = [42, 123, 2026, 7, 100]
FAMILIES = ["TabM", "CatBoost", "MLP", "LogisticRegression"]
ULB = ["V1","V2","V3","V4","V5","V6","V7","V7_Ablation","SMOTE_control",
       "TabM_PLE","TabM_Periodic","TabM_V2_Full","CatBoost","CatBoost_Balanced",
       "MLP","LR_standard","LR_balanced","LR_balanced_audit"]
IEEE = ["TabM_V3","TabM_V4","TabM_V5","TabM_V6","TabM_V7","TabM_V7_Ablation",
        "TabM_PLE","TabM_Periodic","TabM_PLE_Full","CatBoost_Balanced",
        "MLP_weighted","LR_standard","LR_balanced"]
DATASETS = {"ULB_Revised": ULB, "IEEE_CIS": IEEE}
RULE = "Maximum AP_CV temporelle historique par jeu et famille; egalite exacte: nom du modele en ordre lexical croissant."
EVALUATION = dict(
    refit=False, seeds=SEEDS, scores=["raw","platt_cv"],
    metrics=["AP","ROC_AUC","Brier","LogLoss","Brier_fraud"],
    alert_budgets=[0.001,0.005], alert_count_rule="max(1,floor(n*budget))",
    alert_tie_break="identifiant transaction croissant IEEE; ordre chronologique original ULB",
    aggregation="moyenne et ecart-type (ddof=1) des cinq graines; pas un ensemble",
    bootstrap=dict(replications=1000, seed=42, paired=True, ci=0.95,
                   statistic="AP brute moyenne sur les cinq graines; memes transactions reechantillonnees entre modeles"),
    calibration_source="temporal_cv_oof",
    test_policy="une evaluation finale des seuls modeles selectionnes; aucune optimisation ou reselection sur test"
)

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def root():
    for p in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents,
              Path(r"D:\5IIR\Projet capstone")]:
        if (p/"Results"/"Revised").is_dir() and (p/"Results"/"IEEE_CIS").is_dir():
            return p.resolve()
    raise FileNotFoundError("Racine du projet introuvable.")

def sha(path):
    require(path.is_file() and path.stat().st_size > 0, f"Fichier absent/vide : {path}")
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def rel(R,p):
    return p.resolve().relative_to(R.resolve()).as_posix()

def family(name):
    if name.startswith("LR_"): return "LogisticRegression"
    if name.startswith("CatBoost"): return "CatBoost"
    if name.startswith("MLP"): return "MLP"
    return "TabM"

def paths(R,dataset,name):
    ulb=dataset=="ULB_Revised"
    res=R/"Results"/("Revised" if ulb else "IEEE_CIS")
    cal=res/"Calibration_CV"/name
    if not ulb:
        folder=res/("LogisticRegression" if name.startswith("LR_") else name)
        config=folder/"best_config.pkl"
        prefix=name.lower()
        if name.startswith("CatBoost"): prefix,ext="catboost","cbm"
        elif name.startswith("LR_"): ext="pkl"
        else: ext="pt"
        return folder, config, cal, prefix, ext
    if name in ("V1","V2"):
        folder=res/"TabM_V1_V2"/name
    elif name in ("V3","V4","V5","V6","SMOTE_control"):
        folder=res/"TabM_Imbalance"/name
    elif name in ("V7","V7_Ablation"):
        folder=res/"Contribution"/name
    elif name in ("TabM_PLE","TabM_Periodic"):
        folder=res/"TabM_Embeddings"/name
    elif name=="LR_balanced_audit":
        folder=res/"LogisticRegression_Balanced_Audit"
    elif name in ("LR_standard","LR_balanced"):
        folder=res/"LogisticRegression"
    else:
        folder=res/name
    config=folder/("best_configs.csv" if name in ("LR_standard","LR_balanced") else "best_config.pkl")
    if name=="TabM_V2_Full":
        cal=folder/"Calibration_CV"
    if name.startswith("LR_"): prefix,ext=name.lower(),"pkl"
    elif name.startswith("CatBoost"): prefix,ext="catboost","cbm"
    elif name=="MLP" or name.startswith("TabM_"): prefix,ext=name.lower(),"pt"
    else: prefix,ext="tabm_"+name.lower(),"pt"
    return folder,config,cal,prefix,ext

def score_close(a,b,description):
    require(math.isfinite(float(a)) and math.isfinite(float(b))
            and math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-10),
            f"Score CV divergent : {description}: {a} / {b}")

def csv_summary(path,names):
    df=pd.read_csv(path,usecols=["model","seeds_completed","AP_CV","std_CV"])
    require(len(df)==len(names) and set(df.model)==set(names) and not df.model.duplicated().any(),
            f"Liste de configurations incomplete ou dupliquee : {path}")
    require((df.seeds_completed==5).all(),f"Il manque des graines : {path}")
    require(df.AP_CV.between(0,1).all() and df.std_CV.between(0,1).all(),
            f"Scores non valides : {path}")
    return df

def completion(R,path,names,rows,artifacts):
    marker=path/"completed.pkl"
    record=joblib.load(marker)
    if "models" in record:
        require(set(record["models"])==set(names) and list(record["seeds"])==SEEDS,
                f"Marqueur de fin incompatible : {marker}")
    else:
        require(names==["TabM_V2_Full"] and record.get("calibrations")==5,
                f"Marqueur de fin incompatible : {marker}")
    m=pd.read_csv(path/"metrics_by_seed.csv",usecols=["model","seed"])
    require(len(m)==rows and not m.duplicated().any() and set(m.model)==set(names),
            f"Table par graine incomplete : {path}")
    for n,g in m.groupby("model"):
        require(set(g.seed)==set(SEEDS),f"Graines manquantes : {n}")
    for p in (marker,path/"metrics_by_seed.csv",path/"global_summary.csv"):
        artifacts[rel(R,p)]=sha(p)

def get_config(dataset,name,path):
    if path.suffix==".csv":
        df=pd.read_csv(path)
        row=df[df.model.eq(name.removeprefix("LR_"))]
        require(len(row)==1,f"Ligne historique absente/dupliquee : {name}")
        return row.iloc[0].to_dict()
    c=joblib.load(path)
    if dataset=="IEEE_CIS" and name.startswith("LR_"):
        c=c[name]
    return c

def gather(R):
    files={}
    scores=[]
    for ds,names in DATASETS.items():
        res=R/"Results"/("Revised" if ds=="ULB_Revised" else "IEEE_CIS")
        groups=[(res/"Calibration_CV",[n for n in names if n!="TabM_V2_Full"])]
        if ds=="ULB_Revised":
            groups.append((res/"TabM_V2_Full"/"Calibration_CV",["TabM_V2_Full"]))
        for folder,group in groups:
            summary=csv_summary(folder/"global_summary.csv",group)
            completion(R,folder,group,len(group)*5,files)
            for row in summary.to_dict("records"):
                name=row["model"]
                source,cfgpath,cal,_,_=paths(R,ds,name)
                cfg=get_config(ds,name,cfgpath)
                score_close(row["AP_CV"],cfg["mean_ap"],f"{ds}/{name}")
                score_close(row["std_CV"],cfg["std_ap"],f"{ds}/{name} std")
                files[rel(R,cfgpath)]=sha(cfgpath)
                if ds=="IEEE_CIS" or name=="TabM_V2_Full":
                    sm=source/"comparison_summary.csv"
                    comparison=pd.read_csv(sm,usecols=["model","AP_CV","std_CV"])
                    one=comparison[comparison.model.eq(name)]
                    require(len(one)==1,f"Resume modele invalide : {ds}/{name}")
                    score_close(row["AP_CV"],one.iloc[0].AP_CV,f"{ds}/{name} resume")
                    score_close(row["std_CV"],one.iloc[0].std_CV,f"{ds}/{name} resume std")
                    files[rel(R,sm)]=sha(sm)
                    if not name.startswith("LR_"):
                        done=source/"completed.pkl"
                        rec=joblib.load(done)
                        require(rec.get("models")==5 and rec.get("config")==cfg,
                                f"Refit incompatible : {ds}/{name}")
                        files[rel(R,done)]=sha(done)
                scores.append(dict(dataset=ds,family=family(name),model=name,
                    AP_CV=float(row["AP_CV"]),std_CV=float(row["std_CV"]),
                    seeds_completed=int(row["seeds_completed"]),
                    summary_file=rel(R,folder/"global_summary.csv"),config_file=rel(R,cfgpath)))
    require(len(scores)==31,"Nombre de candidats attendu : 31.")
    scores.sort(key=lambda x:(x["dataset"],FAMILIES.index(x["family"]),-x["AP_CV"],x["model"]))
    winners=[]
    for ds in DATASETS:
        for fam in FAMILIES:
            group=[r for r in scores if r["dataset"]==ds and r["family"]==fam]
            require(bool(group),f"Famille absente : {ds}/{fam}")
            for i,r in enumerate(group,1):
                r["rank_in_family"]=i
                r["selected"]=i==1
            w=dict(group[0])
            name=w["model"]
            source,cfg,cal,prefix,ext=paths(R,ds,name)
            artifacts=[]
            for seed in SEEDS:
                ck=source/f"{prefix}_seed_{seed}.{ext}"
                cp=cal/f"seed_{seed}"/"calibration.pkl"
                rec=joblib.load(cp)
                require(rec.get("calibration_source")=="temporal_cv_oof" and rec.get("epsilon")==1e-7
                        and rec.get("metrics",{}).get("model")==name and rec["metrics"].get("seed")==seed,
                        f"Calibrateur incoherent : {cp}")
                require(hasattr(rec.get("calibrator"),"predict_proba"),f"Calibrateur invalide : {cp}")
                for p in (ck,cp):
                    files[rel(R,p)]=sha(p)
                artifacts.append(dict(seed=seed,checkpoint=rel(R,ck),calibrator=rel(R,cp)))
            w["artifacts"]=artifacts
            w["validation_predictions"]=rel(R,(cal/"validation_predictions.csv") if ds=="ULB_Revised"
                                             else source/"validation_predictions.csv")
            files[w["validation_predictions"]]=sha(R/w["validation_predictions"])
            if ds=="ULB_Revised" and name=="TabM_V2_Full":
                w["scaler"]=rel(R,source/"scaler.pkl")
                files[w["scaler"]]=sha(R/w["scaler"])
            winners.append(w)
    # Les objets de preprocessing seuls sont figes. Les fichiers contenant
    # des transactions ou des labels de test ne sont ni ouverts ni haches.
    for p in (R/"Preprocessing/Revised/protocol.pkl",R/"Preprocessing/Revised/scaler.pkl",
              R/"Preprocessing/IEEE_CIS/protocol.pkl",R/"Preprocessing/IEEE_CIS/preprocessor.pkl"):
        files[rel(R,p)]=sha(p)
    # Verifier aussi la version des modules d'inference historiques sur le PC.
    for n in ("ieee_common.py","ieee_common_v2.py","ieee_cv_calibration.py",
              "ulb_stratified.py","ulb_cv_calibration.py","bootstrap_ap.py",
              "ulb_v2_full.py","final_selection.py"):
        p=R/"IEEE_CIS_Nuit"/n
        files[rel(R,p)]=sha(p)
    return dict(schema="final_selection_v1",rule=RULE,
                exclusions=["ULB exploration initiale","ULB Enhanced","CV stratifiee ULB (sensibilite seulement)",
                            "validation externe et test exclus du choix"],
                criterion="AP_CV",evaluation=EVALUATION,candidates=scores,selected=winners,
                sha256=files)

def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")

def atomic_file(path,data):
    fd,tmp=tempfile.mkstemp(prefix="tmp_selection_",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def tables(manifest):
    cols=["dataset","family","model","AP_CV","std_CV","seeds_completed","rank_in_family","selected","summary_file","config_file"]
    return (pd.DataFrame(manifest["candidates"])[cols],
            pd.DataFrame(manifest["selected"])[cols])

def verify_manifest(R=None):
    R=root() if R is None else Path(R).resolve()
    out=R/"Results"/"Final_Selection"
    p=out/"selection_manifest.json"
    expected=(out/"selection_manifest.sha256").read_text(encoding="utf-8").strip().split()[0]
    require(sha(p)==expected,"Manifeste modifie.")
    m=json.loads(p.read_text(encoding="utf-8"))
    require(m.get("schema")=="final_selection_v1" and m.get("rule")==RULE
            and m.get("evaluation")==EVALUATION and len(m["selected"])==8,"Regle de selection incompatible.")
    for name,digest in m["sha256"].items():
        require(sha(R/name)==digest,f"Artefact modifie depuis la selection : {name}")
    return m

def run(R=None):
    from run_ieee_night import acquire_lock
    R=root() if R is None else Path(R).resolve()
    out=R/"Results"/"Final_Selection"
    out.mkdir(parents=True,exist_ok=True)
    with acquire_lock(out/"selection.lock"):
        payload=gather(R)
        path=out/"selection_manifest.json"
        if path.exists():
            old=json.loads(path.read_text(encoding="utf-8"))
            require({k:v for k,v in old.items() if k!="created_utc"}==payload,
                    "Selection deja figee et donnees differentes. Ne pas ecraser.")
            manifest=old
        else:
            require(not (out/"selection_manifest.sha256").exists(),"Empreinte orpheline : verifier le dossier.")
            manifest=dict(payload,created_utc=datetime.now(timezone.utc).isoformat())
            atomic_file(path,encode(manifest))
        digest=sha(path)
        stamp=out/"selection_manifest.sha256"
        if stamp.exists():
            require(stamp.read_text(encoding="utf-8").strip().split()[0]==digest,
                    "Empreinte existante differente. Ne pas modifier la selection.")
        else:
            atomic_file(stamp,(digest+"  selection_manifest.json\n").encode("ascii"))
        all_candidates,selection=tables(manifest)
        for name,table in (("all_candidates.csv",all_candidates),("selection.csv",selection)):
            content=table.to_csv(index=False,lineterminator="\n").encode("utf-8")
            target=out/name
            if target.exists():
                require(target.read_bytes()==content,f"Table existante differente : {target}")
            else:
                atomic_file(target,content)
        verify_manifest(R)
        print(f"Selection figee : {len(selection)} modeles / {len(all_candidates)} candidats.")
        print("SHA256 :",digest)
        print("Dossier :",out)
        print("Aucun entrainement. Aucun chargement de donnees de test.")
        return all_candidates,selection,manifest
