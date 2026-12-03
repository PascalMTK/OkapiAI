"""Entraînement OkapiAI sur Kaggle (2 cartes T4 de 16 Go) : envoyé par tools/kaggle/publier.py.

Carte 0 : reconnaissance vocale lingala (adaptateur MMS « lin »), qui repart de l'adaptateur du site,
          avec variations de vitesse, de volume et de bruit.
Carte 1 : voix (VITS) en pleine précision, impossible sur la carte de 4 Go du PC :
          Florent (lingala) depuis la voix Open Bible, puis tshiluba depuis la voix validée du site.
          Chaque sauvegarde est écoutée par la reconnaissance vocale ; la voix actuelle du site est
          notée de la même façon pour comparer.

Tout ce qui sert est écrit dans /kaggle/working (récupéré par `publier.py resultats`).
Réglages par variables d'environnement en tête de fichier.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ASR_EPOCHS = 6
FLORENT_EPOCHS, FLORENT_SAVE = 70, 100      # ~17 pas par époque (batch 16)
TSHILUBA_EPOCHS, TSHILUBA_SAVE = 25, 250    # ~100 pas par époque
BATCH = 16

WORK = Path(os.getenv("OKAPI_WORK", "/kaggle/working"))     # Colab, location de GPU… : autre dossier
ROOT = Path(os.getenv("OKAPI_TMP", "/tmp/okapi"))                    # copie du dépôt : disque local, gros points de sauvegarde
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


INPUT = Path(os.getenv("OKAPI_INPUT", "/kaggle/input"))


def n_gpus() -> int:
    import torch
    return torch.cuda.device_count()


def find_input(name: str) -> Path:
    hits = sorted(INPUT.rglob(name))
    if not hits:
        sys.exit(f"{name} introuvable dans {INPUT}")
    return hits[0]


def sh(cmd, **kw):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def setup() -> dict:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp /kaggle/working")
    sh(f"{sys.executable} -m pip install -q coqui-tts soundfile")
    code = find_input("train_voice.py").parent
    lrsc = find_input("metadata.jsonl").parent        # …/lrsc/metadata.jsonl
    data = lrsc.parent
    (ROOT / "tools").mkdir(parents=True, exist_ok=True)
    for f in ("train_voice.py", "train_asr.py"):
        shutil.copy(code / f, ROOT / "tools" / f)
    (ROOT / "dataset" / "sources").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    os.symlink(lrsc, ROOT / "dataset" / "sources" / "lrsc")
    models = ROOT / "backend" / "models"
    for spk in ("florent", "tshiluba"):
        (models / f"voix-{spk}").mkdir(parents=True, exist_ok=True)
        os.symlink(data / f"voix-{spk}-data", models / f"voix-{spk}" / "data")
    # adaptateur du site : point de départ de l'ASR et oreille qui note les voix
    (models / "mms-lin-affine").mkdir(parents=True, exist_ok=True)
    shutil.copy(data / "depart" / "adapter.lin.safetensors", models / "mms-lin-affine")
    asr_out = WORK / "mms-lin-affine"
    asr_out.mkdir(parents=True, exist_ok=True)
    shutil.copy(data / "depart" / "adapter.lin.safetensors", asr_out)

    from huggingface_hub import snapshot_download
    mms = snapshot_download("facebook/mms-1b-all", local_dir="/tmp/mms-1b-all",
                            allow_patterns=["*.json", "model.safetensors", "adapter.lin.safetensors"])
    log("MMS téléchargé :", mms)
    env = dict(os.environ, OKAPI_MMS_DIR=mms, PYTHONUNBUFFERED="1")
    return {"data": data, "env": env, "asr_out": asr_out}


def run_asr(ctx) -> subprocess.Popen:
    env = dict(ctx["env"], CUDA_VISIBLE_DEVICES="0", OKAPI_ASR_OUT=str(ctx["asr_out"]))
    py = f"{sys.executable} tools/train_asr.py"
    script = " && ".join([
        f"{py} eval --adapter affine",                         # test : adaptateur actuel du site
        f"{py} train --init affine --augment --epochs {ASR_EPOCHS} --lr 5e-4 --max-s 15 --val-limit 300",
        f"{py} eval --adapter affine",                         # test : nouvel adaptateur
    ])
    log("ASR lancé sur la carte 0")
    return subprocess.Popen(f"({script}) > {WORK / 'asr.log'} 2>&1", shell=True, cwd=ROOT, env=env)


def keep_voice(speaker: str, current: Path):
    """Copie dans /kaggle/working ce qui sert de la dernière session, libère le disque."""
    runs = sorted((ROOT / "backend" / "models" / f"voix-{speaker}").glob(f"run-{speaker}-*"),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        log(f"{speaker} : aucune session")
        return
    run, dst = runs[-1], WORK / f"voix-{speaker}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("approved_model.pth", "check.json", "config.json", "trainer_0_log.txt"):
        if (run / name).exists():
            shutil.copy(run / name, dst / name)
    scores = json.loads((run / "check.json").read_text()) if (run / "check.json").exists() else {}
    log(f"{speaker} : scores (lettres mal comprises)", json.dumps(scores, indent=1))
    shutil.rmtree(run, ignore_errors=True)
    current.unlink(missing_ok=True)


def run_voices(ctx):
    env = dict(ctx["env"], CUDA_VISIBLE_DEVICES="1" if n_gpus() > 1 else "0")
    py = [sys.executable, "tools/train_voice.py"]
    out = open(WORK / "voix.log", "w")

    def step(*args):
        log("voix :", " ".join(args))
        subprocess.run(py + list(args), cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=False)

    import torch
    for speaker, start, epochs, save, lr in (
        ("florent", None, FLORENT_EPOCHS, FLORENT_SAVE, "2e-5"),
        ("tshiluba", "tshiluba_actuel.pth", TSHILUBA_EPOCHS, TSHILUBA_SAVE, "5e-5"),
    ):
        # voix actuelle du site, notée par la même oreille pour comparer
        current = Path(f"/tmp/actuel-{speaker}.pth")
        src = ctx["data"] / "depart" / f"{speaker}_actuel.pth"
        if src.exists():
            shutil.copy(src, current)
        args = ["train", "--speaker", speaker, "--epochs", str(epochs), "--batch", str(BATCH),
                "--lr", lr, "--save-step", str(save), "--keep", "40"]
        if start:
            args += ["--from", str(ctx["data"] / "depart" / start)]
        step(*args)
        step("check", "--speaker", speaker, "--asr", "local", "--pick", "best",
             *(["--also", str(current)] if current.exists() else []))
        keep_voice(speaker, current)
        torch.cuda.empty_cache()
    out.close()


def main():
    ctx = setup()
    if n_gpus() < 2:   # une seule carte : les voix d'abord (plus courtes), puis la reconnaissance
        log("une seule carte : voix puis reconnaissance, l'une après l'autre")
        run_voices(ctx)
        asr = run_asr(ctx)
        asr.wait()
        (WORK / "fini.json").write_text(json.dumps({"minutes": round((time.time() - T0) / 60),
                                                    "asr_code": asr.returncode}))
        return
    asr = run_asr(ctx)
    try:
        run_voices(ctx)
    finally:
        log("voix finies ; attente de l'ASR…")
        asr.wait()
        log("ASR fini, code", asr.returncode)
        (WORK / "fini.json").write_text(json.dumps({"minutes": round((time.time() - T0) / 60),
                                                    "asr_code": asr.returncode}))


if __name__ == "__main__":
    main()
