"""Exécution séquentielle des notebooks dans des processus indépendants."""
from pathlib import Path
import argparse, subprocess, sys, os, json, datetime, traceback, importlib.util
P=Path(__file__).resolve().parent
STAGES=[
"00_logreg_ieee_cis.ipynb","01_catboost_ieee_cis.ipynb","02_mlp_ieee_cis.ipynb",
"03_tabm_v3_ieee_cis.ipynb","04_tabm_v4_ieee_cis.ipynb","05_tabm_v5_ieee_cis.ipynb",
"06_tabm_v6_ieee_cis.ipynb","07_tabm_v7_ieee_cis.ipynb","08_tabm_ple_ieee_cis.ipynb",
"09_tabm_periodic_ieee_cis.ipynb","10_tabm_ablation_ieee_cis.ipynb","11_calibration_ieee_cis.ipynb"]
def worker(nb):
    nb=Path(nb).resolve()
    if nb.parent!=P or not nb.is_file():raise ValueError("Notebook hors pack.")
    sys.path.insert(0,str(P));os.chdir(P)
    ns={"__name__":"__main__"}
    for i,c in enumerate(json.loads(nb.read_text(encoding="utf-8"))["cells"],1):
        if c["cell_type"]=="code":
            print(f"\n--- {nb.name} | cellule {i} ---",flush=True)
            exec(compile("".join(c["source"]),str(nb)+f":cell_{i}","exec"),ns)
def acquire_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=open(path,"a+b")
    try:
        f.seek(0,2)
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close();raise RuntimeError("Une autre chaîne d'entraînement est déjà active.")
    return f
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--worker",help=argparse.SUPPRESS)
    a.add_argument("--skip-lr",action="store_true",help="Passer la LR seulement si elle est déjà terminée.")
    a.add_argument("--from-stage",type=int,choices=range(12),default=0,help="Commencer à une étape donnée.")
    a.add_argument("--to-stage",type=int,choices=range(12),default=11,help="S'arrêter après cette étape.")
    a.add_argument("--list",action="store_true",help="Afficher l'ordre d'exécution.")
    opt=a.parse_args()
    if opt.worker:
        worker(opt.worker);return
    if opt.list:
        for i,n in enumerate(STAGES):print(f"{i:02d} {n}")
        return
    if opt.from_stage>opt.to_stage:raise ValueError("--from-stage > --to-stage")
    from ieee_common import root
    R=root();res=R/"Results"/"IEEE_CIS"
    selected=[(i,n) for i,n in enumerate(STAGES) if opt.from_stage<=i<=opt.to_stage and not(opt.skip_lr and i==0)]
    if not selected:raise ValueError("Aucune étape sélectionnée.")
    # Prévol des dépendances des étapes sélectionnées ; ne rien installer automatiquement.
    required={"numpy","pandas","joblib","sklearn","scipy","IPython","threadpoolctl"}
    if any(i==1 for i,_ in selected):required|={"catboost","optuna","sqlalchemy"}
    if any(2<=i<=10 for i,_ in selected):required|={"torch","optuna","sqlalchemy"}
    if any(3<=i<=10 for i,_ in selected):required|={"tabm"}
    if any(i in (8,9) for i,_ in selected):required|={"rtdl_num_embeddings"}
    missing=[n for n in sorted(required) if importlib.util.find_spec(n) is None]
    if missing:raise ImportError(f"Paquets manquants dans {sys.executable}: {missing}")
    if any(2<=i<=10 for i,_ in selected):
        # Contrôle CUDA dans un processus distinct pour ne pas réserver la mémoire GPU dans le lanceur.
        subprocess.run([sys.executable,"-c","import torch; assert torch.cuda.is_available(), 'CUDA indisponible'; print(torch.cuda.get_device_name(0))"],check=True)
    for i,n in selected:
        if not (P/n).is_file():raise FileNotFoundError(P/n)
    if opt.skip_lr or opt.from_stage>0:
        if any(i==11 for i,_ in selected) and not (res/"LogisticRegression"/"comparison_summary.csv").is_file():
            raise FileNotFoundError("LR non terminée. Relancer avec l'étape 0.")
    lock=acquire_lock(res/"night_run.lock")
    logs=res/"Night_logs";logs.mkdir(parents=True,exist_ok=True)
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
    try:
        for i,n in selected:
            logpath=logs/f"{stamp}_{Path(n).stem}.log"
            print(f"\n===== [{i:02d}] {n} | log : {logpath} =====",flush=True)
            with open(logpath,"w",encoding="utf-8") as log:
                child=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--worker",str(P/n)],
                    cwd=P,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",env=env)
                try:
                    for line in child.stdout:
                        print(line,end="",flush=True);log.write(line);log.flush()
                    ret=child.wait()
                except KeyboardInterrupt:
                    print("\nInterruption : attendre l'arrêt du processus en cours.",flush=True)
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:child.terminate();child.wait()
                    raise
            if ret:
                raise RuntimeError(f"Arrêt à l'étape {i:02d} ; code {ret}. Consulter {logpath}. Les sauvegardes restent disponibles.")
            print(f"===== Étape {i:02d} terminée =====",flush=True)
        print("\nToutes les étapes sélectionnées sont terminées. Test final intact.")
    finally:
        lock.close()
if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Chaîne interrompue. Relancer la même commande pour reprendre les travaux.")
        sys.exit(130)
    except Exception:
        traceback.print_exc();sys.exit(1)
