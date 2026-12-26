# -*- coding: utf-8 -*-
"""Assemble le dossier Capstone à partir des fichiers déjà sauvegardés.
Lecture seule : aucun notebook d'entraînement/test n'est exécuté.
Python standard uniquement, aucune installation nécessaire.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

KIT = Path(__file__).resolve().parent
EXPECTED = {
    ("ULB_Revised","TabM_PLE"): .7477537352519666,
    ("ULB_Revised","CatBoost_Balanced"): .7511883594408426,
    ("ULB_Revised","MLP"): .6890354374601052,
    ("ULB_Revised","LR_balanced_audit"): .7355017160745531,
    ("IEEE_CIS","TabM_PLE_Full"): .49153942926949223,
    ("IEEE_CIS","CatBoost_Balanced"): .48694715079176143,
    ("IEEE_CIS","MLP_weighted"): .4094723414917339,
    ("IEEE_CIS","LR_standard"): .3556286800691789,
}
IEEE_NAMES = [
    "00_logreg_ieee_cis", "01_catboost_ieee_cis", "02_mlp_ieee_cis",
    "03_tabm_v3_ieee_cis", "04_tabm_v4_ieee_cis", "05_tabm_v5_ieee_cis",
    "06_tabm_v6_ieee_cis", "07_tabm_v7_ieee_cis", "08_tabm_ple_ieee_cis",
    "09_tabm_periodic_ieee_cis", "10_tabm_ablation_ieee_cis",
    "11_calibration_ieee_cis", "12_tabm_ple_full_ieee_cis",
    "13_calibration_cv_ieee_cis", "14_bootstrap_paired_ieee_ulb",
    "15_ulb_stratified_cv", "16_calibration_cv_ulb", "17_tabm_v2_full_ulb",
    "18_calibration_bootstrap_v2_full_ulb", "19_final_model_selection",
    "20_final_test_evaluation",
]
MODULES = [
    "ieee_common.py", "ieee_common_v2.py", "ieee_cv_calibration.py",
    "bootstrap_ap.py", "ulb_stratified.py", "ulb_cv_calibration.py",
    "ulb_v2_full.py", "final_selection.py", "final_test_evaluation.py",
]
# Tableaux agrégés uniquement ; pas de données, poids, caches ou prédictions individuelles.
CSV_NAMES = {
    "comparison_summary.csv", "cv_results.csv", "validation_metrics.csv",
    "validation_alert_budgets.csv", "training_runs.csv", "metrics_by_seed.csv",
    "metrics_summary.csv", "global_summary.csv", "calibration_metrics.csv",
    "alerts_by_seed.csv", "alerts_summary.csv", "alert_summary.csv", "alert_budgets.csv",
    "ap_confidence_intervals.csv", "paired_comparisons.csv",
    "paired_comparisons_all.csv", "paired_comparisons_focus.csv",
    "ap_by_seed.csv", "bootstrap_draws.csv", "protocol.csv",
    "fold_metrics.csv", "prediction_sources.csv", "all_candidates.csv", "selection.csv",
    "final_comparison.csv", "dataset_summary.csv", "validation_replay.csv",
    "split_summary_train_val.csv", "temporal_folds_summary.csv", "audit_train_features.csv",
}
JSON_NAMES = {"selection_manifest.json","selection_manifest.sha256","completed.json","run_manifest.json","protocol.json"}
ULB_STEMS = (
    "preprocessing_v2", "preprocessing_ieee_cis", "logreg_revised", "catboost_revised",
    "catboost_balanced_revised", "logreg_balanced_audit_revised", "mlp_revised",
    "tabm_v1_v2_revised", "tabm_imbalance_revised", "tabm_imbalance_resume_v6",
    "tabm_v7_adaptive", "tabm_v7_ablation", "tabm_embeddings_revised", "tabm_periodic_revised",
    "calibration_metrics_complete", "calibration_evaluation", "calibration_v7",
)
SKIP = {"capstone_gpu","venv",".venv","env",".git",".ipynb_checkpoints","__pycache__",
        "dataset","datasets","results","preprocessing","ieee_cis_nuit","documentation",
        "node_modules","envoi_prof_capstone","kit_prof","preparation_envoi_prof","preparation_prof",
        "notebooks_prof","results_portables"}
REQUIRED = {
    "Results/IEEE_CIS/Calibration_CV/global_summary.csv": 13,
    "Results/Revised/Calibration_CV/global_summary.csv": 17,
    "Results/Revised/TabM_V2_Full/Calibration_CV/global_summary.csv": 1,
    "Results/Revised/Stratified_CV/comparison_summary.csv": 9,
    "Results/Bootstrap_External/IEEE_CIS/ap_confidence_intervals.csv": 13,
    "Results/Bootstrap_External/ULB_Revised/ap_confidence_intervals.csv": 17,
    "Results/Bootstrap_External/IEEE_CIS/paired_comparisons_focus.csv": 3,
    "Results/Bootstrap_External/ULB_Revised/paired_comparisons_focus.csv": 5,
    "Results/Revised/TabM_V2_Full/Bootstrap_External/ap_confidence_intervals.csv": None,
    "Results/Revised/TabM_V2_Full/Bootstrap_External/paired_comparisons_focus.csv": 5,
    "Results/Final_Selection/all_candidates.csv": 31,
    "Results/Final_Selection/selection.csv": 8,
    "Results/Final_Test/final_comparison.csv": 8,
    "Results/Final_Test/metrics_by_seed.csv": 80,
    "Results/Final_Test/paired_comparisons.csv": 12,
    "Results/Final_Test/alert_summary.csv": 32,
    "Results/Final_Test/dataset_summary.csv": 2,
    "Results/Final_Test/validation_replay.csv": None,
}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load_rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames: raise ValueError(f"CSV sans en-tête : {p}")
        return list(reader)
def require(ok,message):
    if not ok: raise ValueError(message)
def validate(root):
    absent=[name for name in REQUIRED if not (root/name).is_file()]
    absent += ["Results/Final_Selection/"+x for x in ("selection_manifest.json","selection_manifest.sha256") if not (root/"Results/Final_Selection"/x).is_file()]
    if not (root/"Results/Final_Test/completed.json").is_file(): absent.append("Results/Final_Test/completed.json")
    if absent: raise FileNotFoundError("Fichiers indispensables manquants :\n  "+"\n  ".join(absent))
    for name, count in REQUIRED.items():
        rows=load_rows(root/name)
        require(bool(rows),f"CSV vide : {name}")
        if count is not None: require(len(rows)==count,f"Nombre de lignes inattendu ({len(rows)} au lieu de {count}) : {name}")
    for name in ("Results/IEEE_CIS/Calibration_CV/global_summary.csv","Results/Revised/Calibration_CV/global_summary.csv","Results/Revised/TabM_V2_Full/Calibration_CV/global_summary.csv"):
        require(all(int(float(r["seeds_completed"]))==5 for r in load_rows(root/name)),f"Calibration incomplète : {name}")
    final=load_rows(root/"Results/Final_Test/final_comparison.csv")
    values={(r["dataset"],r["model"]):float(r["AP_raw_mean"]) for r in final}
    require(values.keys()==EXPECTED.keys(),"Les modèles de test ne correspondent pas au bilan Word.")
    require(all(math.isclose(values[k],v,rel_tol=0,abs_tol=1e-9) for k,v in EXPECTED.items()),"Les AP de test ne correspondent pas au bilan Word. Ne pas envoyer.")
    selection=load_rows(root/"Results/Final_Selection/selection.csv")
    require({(r["dataset"],r["model"]) for r in selection}==EXPECTED.keys(),"Sélection finale incohérente.")
    manifest=root/"Results/Final_Selection/selection_manifest.json"
    stamp=(root/"Results/Final_Selection/selection_manifest.sha256").read_text(encoding="utf-8-sig").split()[0]
    require(sha(manifest)==stamp,"Le manifeste de sélection ne correspond pas à son empreinte.")
    completed=json.loads((root/"Results/Final_Test/completed.json").read_text(encoding="utf-8-sig"))
    require(completed.get("models")==8 and completed.get("predictions")==40 and completed.get("selection_sha256")==stamp,"Marqueur de fin final incohérent.")
    # Ne pas lire les caches de prédictions ou le test : valider uniquement les agrégats.
    n=0
    for rel,expected in completed.get("sha256",{}).items():
        path=root/"Results/Final_Test"/rel
        if path.name in CSV_NAMES or path.name=="run_manifest.json":
            require(path.is_file() and sha(path)==expected,f"Empreinte du résultat final différente : {rel}")
            n+=1
    require(n>=9,"Empreintes de résultats finaux incomplètes.")
    return stamp,n

def markdown(s):
    return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}

def make_reader(stage):
    # Le seul code exécuté par le script est ce lecteur de CSV écrit ici.
    intro = """# Lecture des résultats expérimentaux

Les tableaux ci-dessous proviennent directement des fichiers CSV du dossier Results.
Aucune valeur n'est saisie manuellement. Ce notebook ne réentraîne aucun modèle,
ne charge pas les données de test et ne recalcule pas leurs prédictions.

L'AP CV sert à sélectionner les variantes ; l'AP externe caractérise la généralisation.
L'AP test correspond exclusivement à l'évaluation finale figée.
"""
    setup = '''from pathlib import Path
import csv

# Peut être lancé depuis le dossier de l'archive extraite ou IEEE_CIS_Nuit.
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/"Results"/"Final_Test"/"final_comparison.csv").is_file())

def tableau(chemin, colonnes=None):
    with (ROOT/chemin).open(encoding="utf-8-sig", newline="") as f:
        lecteur = csv.DictReader(f)
        champs = lecteur.fieldnames
        lignes = list(lecteur)
    colonnes = champs if colonnes is None else [c for c in colonnes if c in champs]
    if not lignes or not colonnes:
        raise ValueError(f"Tableau vide : {chemin}")
    def formater(v):
        try:
            return format(float(v), ".6f").rstrip("0").rstrip(".")
        except (ValueError, TypeError):
            return str(v or "")
    lignes = [[formater(l.get(c)) for c in colonnes] for l in lignes]
    tailles = [max(len(c), *(len(l[i]) for l in lignes)) for i,c in enumerate(colonnes)]
    print(chemin)
    print(" | ".join(c.ljust(w) for c,w in zip(colonnes, tailles)))
    print("-+-".join("-"*w for w in tailles))
    for ligne in lignes:
        print(" | ".join(c.ljust(w) for c,w in zip(ligne, tailles)))
'''
    calcols=["model","AP_CV","AP_raw_mean","Brier_raw_mean","Brier_cal_mean","Brier_fraud_raw_mean","Brier_fraud_cal_mean","LogLoss_raw_mean","LogLoss_cal_mean","seeds_completed"]
    cicol=["model","AP_mean","AP_std_seed","CI_low","CI_high","replications"]
    parts=[
        ("Références et variantes évaluées sur IEEE-CIS", "Results/IEEE_CIS/Calibration_CV/global_summary.csv", ["model","AP_CV","AP_raw_mean","ROC_AUC_raw_mean","seeds_completed"]),
        ("Calibration temporelle IEEE-CIS — global et fraudes seules", "Results/IEEE_CIS/Calibration_CV/global_summary.csv", calcols),
        ("Calibration temporelle ULB Revised", "Results/Revised/Calibration_CV/global_summary.csv", calcols),
        ("Calibration complémentaire V2 Full sur ULB", "Results/Revised/TabM_V2_Full/Calibration_CV/global_summary.csv", calcols),
        ("Bootstrap de validation externe IEEE-CIS", "Results/Bootstrap_External/IEEE_CIS/ap_confidence_intervals.csv", cicol),
        ("Bootstrap de validation externe ULB", "Results/Bootstrap_External/ULB_Revised/ap_confidence_intervals.csv", cicol),
        ("Bootstrap V2 Full ULB", "Results/Revised/TabM_V2_Full/Bootstrap_External/ap_confidence_intervals.csv", cicol),
        ("Comparaisons appariées IEEE-CIS", "Results/Bootstrap_External/IEEE_CIS/paired_comparisons_focus.csv", None),
        ("Comparaisons appariées ULB", "Results/Bootstrap_External/ULB_Revised/paired_comparisons_focus.csv", None),
        ("Validation stratifiée ULB", "Results/Revised/Stratified_CV/comparison_summary.csv", ["model","seeds_completed","AP_OOF_mean","AP_OOF_std_seed","AP_fold_mean","ROC_AUC_mean"]),
        ("Sélection figée avant le test", "Results/Final_Selection/selection.csv", ["dataset","family","model","AP_CV","std_CV","seeds_completed"]),
        ("Scores finaux et intervalles de confiance", "Results/Final_Test/final_comparison.csv", ["dataset","model","AP_CV","AP_raw_mean","AP_raw_std","AP_raw_CI_low","AP_raw_CI_high","ROC_AUC_raw_mean"]),
        ("Calibration finale et fraudes seules", "Results/Final_Test/final_comparison.csv", ["dataset","model","Brier_raw_mean","Brier_platt_cv_mean","LogLoss_raw_mean","LogLoss_platt_cv_mean","Brier_fraud_raw_mean","Brier_fraud_platt_cv_mean"]),
        ("Comparaisons appariées finales", "Results/Final_Test/paired_comparisons.csv", None),
        ("Budgets d'alerte finaux", "Results/Final_Test/alert_summary.csv", ["dataset","model","score","budget","precision_mean","recall_mean","F1_mean"]),
    ]
    cells=[markdown(intro)]
    scope={}
    old=Path.cwd()
    def run_cell(code):
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(code,"<lecture_csv>","exec"),scope)
        output=stream.getvalue()
        cell={"cell_type":"code","metadata":{},"execution_count":1+sum(c["cell_type"]=="code" for c in cells),"source":code.splitlines(keepends=True),"outputs":[]}
        if output:cell["outputs"]=[{"output_type":"stream","name":"stdout","text":output.splitlines(keepends=True)}]
        cells.append(cell)
    try:
        os.chdir(stage)
        run_cell(setup)
        for title,rel,cols in parts:
            cells.append(markdown("## "+title+"\n\nSource : `"+rel+"`.\n"))
            run_cell(f"tableau({rel!r}, {cols!r})")
    finally: os.chdir(old)
    nb={"nbformat":4,"nbformat_minor":4,"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},"language_info":{"name":"python"}},"cells":cells}
    (stage/"21_lecture_resultats.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")

def collect(root,stage,stamp,n_hash):
    missing=[]; audit=[]; nb_info=[]; copied=set()
    def copy(src,dest):
        if not src.is_file():return False
        target=stage/dest
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,target)
        copied.add(Path(dest).as_posix())
        return True
    def notebook(src,dest):
        try:
            nb=json.loads(src.read_text(encoding="utf-8-sig"))
            require(nb.get("nbformat")==4 and isinstance(nb.get("cells"),list),"Format notebook inconnu")
        except Exception as ex:
            missing.append(f"{src.name} : {ex}"); return
        if not copy(src,dest): return
        cells=[c for c in nb["cells"] if c.get("cell_type")=="code"]
        outputs=sum(bool(c.get("outputs")) for c in cells)
        errors=sum(o.get("output_type")=="error" for c in cells for o in c.get("outputs",[]))
        nb_info.append([Path(dest).as_posix(),len(cells),outputs,errors,"Copie fidèle" if outputs else "Sorties non enregistrées ; consulter CSV/journaux"])
        for i,c in enumerate(cells,1):
            code=c.get("source","")
            if isinstance(code,list):code="".join(code)
            hits=len(re.findall(r"\.cuda\s*\(",code))
            if hits:audit.append([Path(dest).as_posix(),f"cellule de code {i}",hits])
    work=root/"IEEE_CIS_Nuit"
    for stem in IEEE_NAMES:
        p=work/(stem+".ipynb")
        if p.is_file(): notebook(p,Path("IEEE_CIS_Nuit")/p.name)
        elif stem!="11_calibration_ieee_cis":missing.append(f"Notebook : {p.name}")
    for name in MODULES:
        p=work/name
        if not copy(p,Path("IEEE_CIS_Nuit")/name):missing.append(f"Module : {name}")
        else:
            code=p.read_text(encoding="utf-8-sig")
            hits=len(re.findall(r"\.cuda\s*\(",code))
            if hits:audit.append([f"IEEE_CIS_Nuit/{name}","module",hits])
    for name in ("run_ieee_night.py","run_calibration_after_ple.ps1","run_v2_after_ulb_calibration.ps1"):
        copy(work/name,Path("IEEE_CIS_Nuit")/name)
    # Chercher les notebooks de prétraitement / ULB Revised sans traverser données et environnements.
    for folder, dirs, files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d.lower() not in SKIP and not d.lower().startswith(("dossier_envoi","kit_envoi","envoi_prof")) and not (Path(folder)/d).is_symlink()]
        for name in sorted(files):
            path=Path(folder)/name
            if path.suffix.lower()!=".ipynb" or path.is_symlink():continue
            stem=path.stem.lower()
            if any(stem.startswith(s) for s in ULB_STEMS):
                notebook(path,path.relative_to(root))
    # Copie de l'étude V2 initiale réellement fournie auparavant (pas un résultat du test).
    notebook(KIT/"References/TabM_V2_exploration_original.ipynb",Path("Historique")/"TabM_V2_exploration_original.ipynb")
    # Résultats agrégés seulement. Ne jamais ouvrir les fichiers de test ou les poids.
    for sub in ("IEEE_CIS","Revised","Bootstrap_External","Final_Selection","Final_Test"):
        base=root/"Results"/sub
        for folder,dirs,files in os.walk(base,followlinks=False):
            dirs[:]=[d for d in dirs if d.lower() not in {"predictions","trials","__pycache__","night_logs"} and not (Path(folder)/d).is_symlink()]
            for name in files:
                p=Path(folder)/name
                if p.is_symlink():continue
                if name in CSV_NAMES or (sub in ("Final_Selection","Final_Test") and name in JSON_NAMES):
                    copy(p,p.relative_to(root))
    for sub in ("IEEE_CIS","Revised"):
        base=root/"Preprocessing"/sub
        for name in ("protocol.json","split_summary_train_val.csv","temporal_folds_summary.csv","audit_train_features.csv"):
            copy(base/name,Path("Preprocessing")/sub/name)
    # Journaux pour les notebooks dont les sorties n'ont pas été conservées.
    logs=root/"Results/IEEE_CIS/Night_logs"
    for entry in nb_info:
        if entry[2] or not entry[0].startswith("IEEE_CIS_Nuit/"):continue
        stem=Path(entry[0]).stem
        for p in sorted(logs.glob("*"+stem+"*.log")):
            if p.stat().st_size<=10*1024*1024:copy(p,p.relative_to(root))
    if missing:raise FileNotFoundError("Sources nécessaires absentes :\n  "+"\n  ".join(missing))
    require(all((stage/path).is_file() for path in REQUIRED),"Un CSV indispensable n'a pas été copié.")
    for name in ("Bilan_experimental_Capstone.docx",):
        require(copy(KIT/name,Path(name)),f"Fichier du kit manquant : {name}")
    shutil.copytree(KIT/"Portabilite_CPU_GPU",stage/"Portabilite_CPU_GPU")
    original_sha=(KIT/"Portabilite_CPU_GPU/source_sha256.txt").read_text().strip()
    same=sha(work/"ieee_common.py")==original_sha
    status=("La version originale du module correspond à la source de la proposition."
            if same else "La version locale du module diffère de la source de la proposition : vérifier le diff avant toute utilisation.")
    (stage/"Portabilite_CPU_GPU/Verification_source.txt").write_text(status+"\n",encoding="utf-8")
    make_reader(stage)
    def write_csv(name,header,rows):
        with (stage/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    write_csv("Inventaire_notebooks.csv",["notebook","cellules_code","cellules_avec_sortie","sorties_erreur","provenance"],nb_info)
    write_csv("Audit_appels_cuda.csv",["source","emplacement","appels_cuda_directs"],audit)
    (stage/"LIRE_MOI.txt").write_text(
        "Projet Capstone – Bilan des nouvelles expériences\n\n"
        "Nous avons placé le bilan Word en premier. Le notebook 21_lecture_resultats.ipynb "
        "affiche les véritables CSV sauvegardés, sans entraîner ni évaluer un modèle.\n\n"
        "IEEE_CIS_Nuit : notebooks d'origine et modules communs ; les sorties historiques "
        "restent inchangées. Le notebook 11 est une ancienne calibration sur validation externe ; "
        "les conclusions finales reposent sur la calibration CV (13, 16 et 18).\n"
        "Results : résultats agrégés, essais Optuna, calibration, bootstrap, sélection figée et test final.\n"
        "Historique : V2 exploratoire ULB (87,86 %), distinct du test final.\n"
        "Portabilite_CPU_GPU : proposition séparée pour le module historique ; non réévaluée.\n"
        "Inventaire_notebooks.csv et Audit_appels_cuda.csv : état des sorties et contrôle statique des appels directs.\n\n"
        "Les sources des résultats restent inchangées. Les données brutes, poids, caches et "
        "prédictions individuelles ne sont pas joints. Pour entraîner de nouveau, il faudrait les "
        "données et le prétraitement correspondants ; ne pas réexécuter le test final.\n\n"
        f"Manifeste de sélection SHA-256 : {stamp}\n"
        f"Empreintes de fichiers finaux agrégés contrôlées : {n_hash}.\n"
        f"Notebooks originaux copiés : {len(nb_info)}.\n"
        f"Notebooks sans sorties enregistrées : {sum(not r[2] for r in nb_info)} ; consulter les CSV et le notebook de lecture.\n"
        f"Emplacements d'appels .cuda() directs détectés dans les sources historiques : {len(audit)}.\n"
        +status+"\n",encoding="utf-8")
    return len(nb_info),len(audit)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",default=r"D:\5IIR\Projet capstone")
    ap.add_argument("--output",default=None,help="Chemin facultatif du ZIP final")
    args=ap.parse_args()
    root=Path(args.project).resolve()
    require(root.is_dir(),f"Projet introuvable : {root}")
    out=Path(args.output).resolve() if args.output else root/"Dossier_Capstone_Prof.zip"
    require(not out.exists(),f"Le ZIP existe déjà : {out}. Utiliser --output pour un autre nom.")
    print("Vérification des CSV et des manifestes (lecture seule)...")
    stamp,n=validate(root)
    print("Résultats finaux cohérents avec le bilan. Copie des pièces...")
    with tempfile.TemporaryDirectory(prefix="capstone_envoi_") as tmp:
        stage=Path(tmp)/"Capstone"
        stage.mkdir()
        notebooks,audit=collect(root,stage,stamp,n)
        out.parent.mkdir(parents=True,exist_ok=True)
        tempzip=Path(tmp)/"capstone.zip"
        with zipfile.ZipFile(tempzip,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in sorted(stage.rglob("*")):
                if p.is_file():z.write(p,p.relative_to(stage).as_posix())
        with zipfile.ZipFile(tempzip) as z:
            require(z.testzip() is None,"Archive corrompue.")
        shutil.copy2(tempzip,out)
    print(f"TERMINÉ : {out}")
    print(f"{notebooks} notebooks originaux, {audit} emplacements .cuda() historiques recensés.")
    print(f"Taille : {out.stat().st_size/1024/1024:.2f} Mo")
    print("Aucun modèle réentraîné. Aucun accès aux données de test.")
if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"\nSTOP : {exc}",file=sys.stderr)
        sys.exit(1)
