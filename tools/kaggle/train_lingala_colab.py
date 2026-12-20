"""Affinage de la voix lingala d'OkapiAI sur un vrai locuteur natif LRSC (Google Colab GPU T4).

À lancer dans un notebook Google Colab (Exécution -> Modifier le type d'exécution -> T4 GPU) :

    from google.colab import drive
    drive.mount("/content/drive")

    import os, urllib.request
    os.environ["OKAPI_SPEAKER"] = "florent"  # ou un autre locuteur LRSC
    exec(urllib.request.urlopen(
        "https://raw.githubusercontent.com/PascalMTK/OkapiAI/dev/tools/kaggle/train_lingala_colab.py"
    ).read().decode())

Ce script :
  1. installe coqui-tts, datasets et soundfile ;
  2. télécharge le corpus LRSC (BantuLanguagesInitiative/LRSC, CC BY 4.0) depuis Hugging Face ;
  3. prépare les phrases du locuteur choisi (22 050 Hz mono, silences coupés) ;
  4. affine VITS-OpenBible-Lingala en pleine précision sur le GPU T4 (encodeur figé pour garder
     une articulation propre tout en prenant le timbre, le rythme et l'accent du locuteur) ;
  5. évalue chaque sauvegarde avec la reconnaissance vocale MMS lingala et valide la meilleure
     dans `approved_model.pth` ;
  6. sauvegarde `approved_model.pth`, `config.json`, `check.json` et 3 échantillons WAV dans
     Google Drive (`/content/drive/MyDrive/OkapiAI/voix-<speaker>/`).

Ensuite, dans le notebook serveur vocal (`asr_kaggle.py`), il suffit de monter Drive et d'ajouter :
    os.environ["OKAPI_TTS_LN_COQUI"] = "/content/drive/MyDrive/OkapiAI/voix-florent"
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

BRANCH = os.getenv("OKAPI_BRANCH", "dev")
REPO = "https://github.com/PascalMTK/OkapiAI.git"
SPEAKER = os.getenv("OKAPI_SPEAKER", "florent").strip()
EPOCHS = int(os.getenv("OKAPI_EPOCHS", "70"))
BATCH = int(os.getenv("OKAPI_BATCH", "16"))
LR = os.getenv("OKAPI_LR", "2e-5")
SAVE_STEP = int(os.getenv("OKAPI_SAVE_STEP", "100"))
KEEP = int(os.getenv("OKAPI_KEEP", "15"))

ROOT = Path(os.getenv("OKAPI_WORK_ROOT", "/content/OkapiAI"))
DRIVE_DEFAULT = Path("/content/drive/MyDrive/OkapiAI") / f"voix-{SPEAKER}"
SAVE_DIR = Path(os.getenv("OKAPI_SAVE_DIR") or (
    str(DRIVE_DEFAULT) if Path("/content/drive/MyDrive").is_dir() else f"/content/voix-{SPEAKER}-out"
))
SAFE = re.compile(r"[^A-Za-z0-9_.-]")
T0 = time.time()


def log(*args):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *args, flush=True)


def sh(cmd, **kw):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def main():
    log(f"Affinage voix lingala : speaker={SPEAKER}, epochs={EPOCHS}, batch={BATCH}, lr={LR}")
    log(f"Dossier de sauvegarde : {SAVE_DIR}")
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

    # 1. Dépendances
    log("1/5 Installation des dépendances (coqui-tts, datasets, soundfile)…")
    sh([sys.executable, "-m", "pip", "install", "-q", "coqui-tts", "datasets", "soundfile", "imageio-ffmpeg"])

    # 2. Code OkapiAI (branche dev)
    if (ROOT / ".git").is_dir():
        sh(["git", "-C", str(ROOT), "fetch", "origin", BRANCH])
        sh(["git", "-C", str(ROOT), "checkout", BRANCH])
        sh(["git", "-C", str(ROOT), "pull", "--ff-only", "origin", BRANCH])
    else:
        sh(["git", "clone", "--depth", "1", "-b", BRANCH, REPO, str(ROOT)])

    # 3. Téléchargement du corpus LRSC (BantuLanguagesInitiative/LRSC)
    lrsc_dir = ROOT / "dataset" / "sources" / "lrsc"
    meta_path = lrsc_dir / "metadata.jsonl"
    if not (lrsc_dir / "train").is_dir() or not any((lrsc_dir / "train").glob("*.wav")):
        log("2/5 Téléchargement des audios LRSC depuis Hugging Face (CC BY 4.0)…")
        from datasets import Audio, load_dataset
        lrsc_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("BantuLanguagesInitiative/LRSC")
        dur_by_spk = defaultdict(float)
        cnt_by_spk = defaultdict(int)
        with open(meta_path, "w", encoding="utf-8") as meta:
            for split in ds.keys():
                (lrsc_dir / split).mkdir(exist_ok=True)
                split_ds = ds[split].cast_column("audio", Audio(decode=False))
                for row in split_ds:
                    uid = str(row["utterance_id"])
                    name = SAFE.sub("_", uid) + ".wav"
                    wav = lrsc_dir / split / name
                    audio_bytes = (row.get("audio") or {}).get("bytes")
                    if audio_bytes and not wav.exists():
                        wav.write_bytes(audio_bytes)
                    dur = round(float(row.get("duration_s") or 0.0), 3)
                    spk = str(row["speaker_id"])
                    dur_by_spk[spk] += dur
                    cnt_by_spk[spk] += 1
                    meta.write(json.dumps({
                        "audio": wav.relative_to(ROOT / "dataset").as_posix(),
                        "utterance_id": uid,
                        "split": split,
                        "speaker_id": spk,
                        "gender": row.get("gender", ""),
                        "duration": dur,
                        "lingala": (row.get("transcription") or "").strip(),
                        "francais": "",
                        "needs_review": False,
                        "source": "https://huggingface.co/datasets/BantuLanguagesInitiative/LRSC",
                        "licence": "CC BY 4.0",
                    }, ensure_ascii=False) + "\n")
        top = sorted(dur_by_spk.items(), key=lambda kv: kv[1], reverse=True)[:10]
        log("Top locuteurs LRSC :", ", ".join(f"{s} ({d / 60:.1f} min, {cnt_by_spk[s]} phrases)" for s, d in top))
    else:
        log("2/5 Audios LRSC déjà présents.")

    # 4. Préparation + entraînement + validation ASR
    py = [sys.executable, "tools/train_voice.py"]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    log(f"3/5 Préparation du dataset pour {SPEAKER}…")
    sh(py + ["prepare", "--speaker", SPEAKER], cwd=ROOT, env=env)

    log(f"4/5 Entraînement VITS ({EPOCHS} époques, batch={BATCH}, lr={LR})…")
    sh(py + ["train", "--speaker", SPEAKER, "--epochs", str(EPOCHS), "--batch", str(BATCH),
             "--lr", LR, "--save-step", str(SAVE_STEP), "--keep", str(KEEP)], cwd=ROOT, env=env)

    log("5/5 Validation des sauvegardes par reconnaissance vocale (MMS lingala) + échantillons…")
    sh(py + ["check", "--speaker", SPEAKER, "--asr", "local", "--pick", "best", "--wide", "30"], cwd=ROOT, env=env)
    sh(py + ["sample", "--speaker", SPEAKER], cwd=ROOT, env=env)

    # 5. Copie dans Google Drive / dossier de sortie
    runs = sorted((ROOT / "backend" / "models" / f"voix-{SPEAKER}").glob(f"run-{SPEAKER}-*"),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit("Aucun dossier run-* trouvé après entraînement.")
    run = runs[-1]
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for fname in ("approved_model.pth", "best_model.pth", "config.json", "check.json", "trainer_0_log.txt"):
        src = run / fname
        if src.exists():
            shutil.copy2(src, SAVE_DIR / fname)
            copied.append(fname)
    sample_dir = ROOT / "comparaison-voix"
    if sample_dir.is_dir():
        for wav in sorted(sample_dir.glob("*.wav")):
            shutil.copy2(wav, SAVE_DIR / wav.name)
            copied.append(wav.name)
    log(f"Terminé ! Fichiers sauvegardés dans {SAVE_DIR} : {', '.join(copied)}")
    if (SAVE_DIR / "check.json").exists():
        log("Scores CER (lettres mal comprises) :", (SAVE_DIR / "check.json").read_text(encoding="utf-8"))
    if (SAVE_DIR / "approved_model.pth").exists():
        log("Pour utiliser cette voix dans asr_kaggle.py, ajoute :")
        log(f'  os.environ["OKAPI_TTS_LN_COQUI"] = "{SAVE_DIR}"')
    else:
        log("Attention : aucune sauvegarde n'est passée sous 12% de CER (voir check.json).")


if __name__ == "__main__":
    main()
