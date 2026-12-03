"""Envoie l'entraînement OkapiAI sur Kaggle et récupère les résultats (jeton dans ~/.kaggle).

  python tools/kaggle/publier.py donnees     # LRSC + données des voix + points de départ (~2 Go, une fois)
  python tools/kaggle/publier.py code        # train_asr.py / train_voice.py (à chaque modification)
  python tools/kaggle/publier.py lancer      # lance tools/kaggle/okapi_train.py sur 2 cartes T4
                                             # (OKAPI_KAGGLE_GPU=NvidiaTeslaP100 : une carte P100)
  python tools/kaggle/publier.py etat        # où en est le calcul
  python tools/kaggle/publier.py resultats   # télécharge dans backend/models/kaggle/<date>/

Rien n'est installé automatiquement sur le site : comparer les scores, écouter, puis copier
approved_model.pth / adapter.lin.safetensors à leur place (voir README).
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
USER = os.getenv("KAGGLE_USER", "pascalmutaka")
DATA_ID, CODE_ID, KERNEL_ID = f"{USER}/okapi-voix-data", f"{USER}/okapi-code", f"{USER}/okapi-entrainement"
STAGE = Path(os.getenv("OKAPI_KAGGLE_STAGE", "D:/okapi-data/kaggle"))
MODELS = ROOT / "backend" / "models"
CURRENT = {   # voix servies aujourd'hui par tools/voice_server.py
    "florent": MODELS / "voix-florent" / "run-florent-November-21-2026_03+38PM-3069fb8" / "approved_model.pth",
    "tshiluba": MODELS / "voix-tshiluba" / "run-tshiluba-November-21-2026_09+39AM-c0118bf" / "approved_model.pth",
}


def kaggle(*args, check=True):
    print("$ kaggle", " ".join(args), flush=True)
    return subprocess.run([sys.executable, "-m", "kaggle", *args], check=check)


def exists(kind: str, ref: str) -> bool:
    r = subprocess.run([sys.executable, "-m", "kaggle", kind, "status", ref], capture_output=True, text=True)
    return r.returncode == 0 and "404" not in r.stdout + r.stderr


def link_tree(src: Path, dst: Path):
    """Copie par liens physiques (même disque D:) : aucun espace en plus."""
    for f in src.rglob("*"):
        if f.is_file():
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            if not t.exists():
                try:
                    os.link(f, t)
                except OSError:
                    shutil.copy2(f, t)


def meta(folder: Path, ref: str, title: str, licence: str):
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"id": ref, "title": title, "licenses": [{"name": licence}]}, indent=1), encoding="utf-8")


def publish(folder: Path, ref: str, note: str):
    if exists("datasets", ref):
        kaggle("datasets", "version", "-p", str(folder), "-m", note, "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(folder), "-r", "zip")   # privé par défaut


def cmd_donnees():
    import torch
    d = STAGE / "donnees"
    link_tree(ROOT / "dataset" / "sources" / "lrsc", d / "lrsc")
    for spk in ("florent", "tshiluba"):
        link_tree(MODELS / f"voix-{spk}" / "data", d / f"voix-{spk}-data")
    dep = d / "depart"
    dep.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODELS / "mms-lin-affine" / "adapter.lin.safetensors", dep)
    for spk, src in CURRENT.items():
        dst = dep / f"{spk}_actuel.pth"
        if not dst.exists():
            state = torch.load(src, map_location="cpu", weights_only=False)
            state["epoch"] = 0       # le trainer coqui l'exige pour repartir de ce fichier
            torch.save(state, dst)
    meta(d, DATA_ID, "okapi-voix-data", "CC-BY-SA-4.0")
    publish(d, DATA_ID, "données OkapiAI")


def cmd_code():
    d = STAGE / "code"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("train_asr.py", "train_voice.py"):
        shutil.copy2(ROOT / "tools" / f, d / f)
    meta(d, CODE_ID, "okapi-code", "CC0-1.0")
    publish(d, CODE_ID, time.strftime("code %Y-%m-%d %H:%M"))


def cmd_lancer():
    d = STAGE / "kernel"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "okapi_train.py", d / "okapi_train.py")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL_ID, "title": "okapi-entrainement", "code_file": "okapi_train.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": os.getenv("OKAPI_KAGGLE_GPU", "NvidiaTeslaT4"),
        "dataset_sources": [DATA_ID, CODE_ID], "kernel_sources": [], "competition_sources": [],
    }, indent=1), encoding="utf-8")
    kaggle("kernels", "push", "-p", str(d))


def cmd_etat():
    kaggle("kernels", "status", KERNEL_ID)


def cmd_resultats():
    dst = MODELS / "kaggle" / time.strftime("%Y-%m-%d_%H%M")
    dst.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", KERNEL_ID, "-p", str(dst))
    print(f"Résultats -> {dst}")
    for f in sorted(dst.rglob("check.json")):
        print(f.parent.name, json.loads(f.read_text(encoding="utf-8")))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("donnees", "code", "lancer", "etat", "resultats"):
        sys.exit(__doc__)
    globals()[f"cmd_{sys.argv[1]}"]()
