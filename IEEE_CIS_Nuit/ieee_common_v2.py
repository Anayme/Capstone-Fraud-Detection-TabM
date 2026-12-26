"""Module mutualisé pour les nouvelles expériences IEEE-CIS (device CPU/GPU).

Le module historique ieee_common.py reste inchangé : ses outils de données,
de sauvegarde et d'évaluation sont importés, pas recopiés.
La nouvelle expérience possède un dossier et un manifeste propres.
Aucun accès au test final.
"""
from pathlib import Path
import gc, time, random, importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
import ieee_common as legacy
from ieee_common import (
    root, digest, sha, atomic_dump, atomic_csv, atomic_torch, read_pt,
    load_folds, load_base, trial_study, evaluate_scores, cat_frame,
    SEEDS, N_TRIALS, EPOCHS, BATCH, THREADS, FIXED,
)
from sklearn.metrics import average_precision_score

FULL_NAME = "TabM_PLE_Full"
PLE_NAMES = ("TabM_PLE", FULL_NAME)
SEARCH_SPACE = {
    "k": [4, 8, 16], "n_blocks": [1, 4], "d_block": [64, 128, 256],
    "dropout": [0., .3], "lr": [1e-4, 5e-3], "wd": [1e-6, 1e-2],
    "pos_weight": [1., 1000.], "n_bins": [2, 128],
    "d_embedding": [8, 16, 24, 32],
}

def get_device(device=None):
    import torch
    d = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if d.type not in ("cuda", "cpu"):
        raise ValueError("Choisir cpu ou cuda.")
    if d.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA non disponible. Utilisez DEVICE='cpu' ou None.")
        if d.index is None:
            d = torch.device("cuda", torch.cuda.current_device())
    return d

def free_memory(device):
    import torch
    gc.collect()
    if get_device(device).type == "cuda":
        torch.cuda.empty_cache()

def seed_all(seed, device=None):
    import torch
    device = get_device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

def setup_full(reference, device):
    import torch
    R = root()
    D = R / "Preprocessing" / "IEEE_CIS"
    O = R / "Results" / "IEEE_CIS" / FULL_NAME
    O.mkdir(parents=True, exist_ok=True)
    p = joblib.load(D / "protocol.pkl")
    assert p["version"] == "IEEE_CIS_FDB67_temporal_v1"
    assert p["seeds"] == SEEDS and p["n_trials"] == N_TRIALS and p["n_splits"] == 3
    versions = {k: md.version(k) for k in ("torch", "optuna", "scikit-learn", "tabm", "rtdl-num-embeddings")}
    manifest = dict(
        name=FULL_NAME, version="ieee_full_ple_v1",
        preproc={f: sha(D / f) for f in ("protocol.pkl", "temporal_folds.pkl", "data_no_smote.pkl")},
        code_hash=sha(Path(__file__)), legacy_code_hash=sha(Path(legacy.__file__)),
        seeds=SEEDS, n_trials=N_TRIALS, epochs=EPOCHS, batch=BATCH,
        search_space=SEARCH_SPACE, reference=reference, versions=versions,
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        loss="weighted",
    )
    path = O / "run_manifest.pkl"
    if path.exists():
        if joblib.load(path) != manifest:
            raise RuntimeError("Manifeste différent : ne pas mélanger des résultats de protocoles ou de devices différents.")
    else:
        if any(O.iterdir()):
            raise RuntimeError("Résultats déjà présents sans manifeste. Ne pas les écraser.")
        atomic_dump(manifest, path)
    print(FULL_NAME, "| dossier :", O, "| device :", device, flush=True)
    return D, O, digest(manifest)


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
    if name in PLE_NAMES:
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
    if name in PLE_NAMES:
        from rtdl_num_embeddings import compute_bins
        bins=[b.detach().cpu().clone() for b in compute_bins(x,n_bins=int(p["n_bins"]))]
        assert len(bins)==x.shape[1] and all(len(b)>=2 for b in bins)
    model=make_neural(name,p,d,bins,device)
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
                          generator=gen.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None),progress)
    params=sum(v.numel() for v in model.parameters() if v.requires_grad)
    return model,bins,history,prior_seconds+time.perf_counter()-start,params

def suggest_full(t):
    """L'architecture et tous les paramètres PLE/pondération sont réglés ensemble."""
    return dict(
        loss="weighted",
        k=t.suggest_categorical("k", SEARCH_SPACE["k"]),
        n_blocks=t.suggest_int("n_blocks", *SEARCH_SPACE["n_blocks"]),
        d_block=t.suggest_categorical("d_block", SEARCH_SPACE["d_block"]),
        dropout=t.suggest_float("dropout", *SEARCH_SPACE["dropout"]),
        lr=t.suggest_float("lr", *SEARCH_SPACE["lr"], log=True),
        wd=t.suggest_float("wd", *SEARCH_SPACE["wd"], log=True),
        pos_weight=t.suggest_float("pos_weight", *SEARCH_SPACE["pos_weight"], log=True),
        n_bins=t.suggest_int("n_bins", *SEARCH_SPACE["n_bins"], log=True),
        d_embedding=t.suggest_int("d_embedding", 8, 32, step=8),
    )


def reference_params():
    """Premier essai : meilleur PLE historique, choisi sur l'AP CV uniquement."""
    path = root() / "Results" / "IEEE_CIS" / "TabM_PLE" / "best_config.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Configuration PLE historique introuvable : {path}")
    cfg = joblib.load(path)
    p = cfg["params"]
    if p.get("loss") != "weighted":
        raise ValueError("Le modèle de référence doit être PLE à BCE pondérée.")
    initial = {k: p[k] for k in SEARCH_SPACE}
    for key in ("k", "d_block", "d_embedding"):
        if initial[key] not in SEARCH_SPACE[key]:
            raise ValueError(f"Valeur historique hors espace de recherche : {key}={initial[key]}")
    for key in ("n_blocks", "dropout", "lr", "wd", "pos_weight", "n_bins"):
        lo, hi = SEARCH_SPACE[key]
        if not lo <= initial[key] <= hi:
            raise ValueError(f"Valeur historique hors espace de recherche : {key}={initial[key]}")
    return initial


def run_ple_full(device=None):
    import torch
    from rtdl_num_embeddings import compute_bins
    device = get_device(device)
    torch.set_num_threads(THREADS)
    initial = reference_params()
    D,O,sig = setup_full(initial, device)
    fs = load_folds(D)

    # Contrôle initial sur un fold du train (aucun échantillon externe).
    first = fs[0]
    smoke = dict(initial, loss="weighted")
    bins = compute_bins(torch.as_tensor(first["X_train"]), n_bins=int(smoke["n_bins"]))
    model = make_neural(FULL_NAME, smoke, first, bins, device)
    x = torch.as_tensor(first["X_train"][:BATCH], dtype=torch.float32, device=device)
    c = torch.as_tensor(first["X_train_cat"][:BATCH], dtype=torch.long, device=device)
    y = torch.as_tensor(first["y_train"][:BATCH], dtype=torch.float32, device=device)
    z = model(x_num=x, x_cat=c)
    assert z.shape == (len(x), smoke["k"], 1)
    l = loss_neural(z,y,smoke)
    assert torch.isfinite(l).item()
    l.backward()
    assert all(torch.isfinite(v.grad).all().item() for v in model.parameters() if v.grad is not None)
    del model,x,c,y,z,l,bins,first
    free_memory(device)
    print("Forward/backward :", device, "OK", flush=True)

    def evaluate(p, number):
        # Cache par configuration, comme dans le protocole d'origine.
        folder = O / "Trials" / digest(dict(p=p, signature=sig, epochs=EPOCHS))
        folder.mkdir(parents=True, exist_ok=True)
        histories = []
        for fold in fs:
            i = fold["fold"]
            path = folder / f"fold_{i}.pkl"
            progress = folder / f"fold_{i}_progress.pt"
            if path.is_file():
                r = joblib.load(path)
                assert r["signature"] == sig and r["p"] == p and len(r["history"]) == EPOCHS
                print(f"Fold {i} sauvegardé : repris", flush=True)
            else:
                print(f"{FULL_NAME} essai {number} | fold {i}/3", flush=True)
                try:
                    m,b,h,seconds,npar = fit_neural(FULL_NAME,p,fold,42,EPOCHS,progress,sig,"eval",device=device)
                    r = dict(p=p,signature=sig,history=h,seconds=seconds,n_parameters=npar)
                    atomic_dump(r,path)
                    if progress.exists(): progress.unlink()
                    del m,b
                except torch.cuda.OutOfMemoryError:
                    if progress.exists(): progress.unlink()
                    # Ne pas modifier le batch en cours d'étude : l'essai n'est pas réussi.
                    raise FloatingPointError("Configuration trop volumineuse pour la mémoire GPU.") from None
                except FloatingPointError:
                    if progress.exists(): progress.unlink()
                    raise
                finally:
                    free_memory(device)
            histories.append(r["history"])
            print(f"Fold {i} AP max={max(r['history']):.6f} | {r['seconds']:.1f}s", flush=True)
        ar = np.asarray(histories)
        j = int(ar.mean(axis=0).argmax())
        return dict(params=p,epochs=j+1,mean_ap=float(ar[:,j].mean()),
                    std_ap=float(ar[:,j].std(ddof=1)),fold_ap=ar[:,j].tolist(),signature=sig)

    # 20 essais réussis au total, référence PLE comprise.
    # Le score de sélection n'utilise que les trois folds internes.
    print("Premier essai (référence PLE historique) :", initial, flush=True)
    cfg = trial_study(FULL_NAME,O,sig,suggest_full,evaluate,initial)
    del fs
    free_memory(device)

    # Réentraînement sur le train complet avec les 5 graines existantes.
    # L'époque est fixée par la CV, pas par la validation externe.
    base = load_base(D)
    rows = []
    for seed in SEEDS:
        path = O / f"{FULL_NAME.lower()}_seed_{seed}.pt"
        progress = O / f"seed_{seed}_progress.pt"
        if path.exists():
            ck = read_pt(path)
            assert ck["signature"] == sig and ck["config"] == cfg and ck["seed"] == seed
            print(FULL_NAME,seed,"déjà sauvegardé",flush=True)
        else:
            m,b,h,seconds,npar = fit_neural(FULL_NAME,cfg["params"],base,seed,cfg["epochs"],
                                           progress,sig,device=device)
            ck = dict(signature=sig,config=cfg,seed=seed,model=cpu_state(m),bins=b,
                      seconds=seconds,n_parameters=npar,numerical_names=base["feature_names_num"],
                      cat_cardinalities=base["cat_cardinalities"])
            atomic_torch(ck,path)
            if progress.exists(): progress.unlink()
            del m,b
            free_memory(device)
        rows.append(dict(seed=seed,epochs=cfg["epochs"],seconds=ck["seconds"],
                         trainable_parameters=ck["n_parameters"],checkpoint=path.name))
        print(FULL_NAME,seed,ck["seconds"],flush=True)
        del ck

    # La validation externe est évaluée après le choix de configuration.
    ev = tensors(base,"val")
    def predict(seed):
        ck = read_pt(O / f"{FULL_NAME.lower()}_seed_{seed}.pt")
        assert ck["signature"] == sig and ck["config"] == cfg
        m = make_neural(FULL_NAME,cfg["params"],base,ck["bins"],device)
        m.load_state_dict(ck["model"])
        a = neural_predict(m,ev)
        del m,ck
        free_memory(device)
        return a
    evaluate_scores(O,FULL_NAME,base,cfg,predict,rows)
    return cfg
