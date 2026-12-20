"""Affinage de la voix lingala d'OkapiAI à partir de vidéos ou d'une chaîne YouTube (Colab GPU T4).

Gère automatiquement les podcasts mixtes (français + lingala) et les vidéos avec invités :
  1. Télécharge l'audio des vidéos (ou des vidéos d'une chaîne YouTube) via yt-dlp ;
  2. Optionnel : sépare la voix de la musique de fond (OKAPI_DENOISE=1, via demucs) ;
  3. Découpe la parole en phrases propres de 2 à 10 s (Silero VAD) ;
  4. Garde uniquement la voix du présentateur principal (empreintes vocales WavLM) ;
  5. Transcrit chaque segment en lingala (MMS lin) et en français (MMS fra) :
     - écarte les phrases 100 % françaises, bruitées ou mal articulées ;
     - garde le vrai lingala parlé (y compris avec quelques mots français façon Kinshasa) ;
  6. Affine VITS-OpenBible-Lingala (encodeur figé) sur cette voix, valide avec MMS ASR
     (`approved_model.pth`) et sauvegarde le modèle + échantillons WAV dans Google Drive.

CONSENTEMENT OBLIGATOIRE : ce script reproduit la voix d'une personne réelle. Ne l'utiliser
que sur des enregistrements dont le locuteur a donné son accord écrit pour qu'OkapiAI
apprenne et diffuse sa voix (et dont on détient les droits). Sans accord, utiliser plutôt
`train_lingala_colab.py` (corpus LRSC, locuteurs consentants, CC BY 4.0).

Usage dans un notebook Google Colab (Exécution -> Modifier le type d'exécution -> T4 GPU) :

    from google.colab import drive
    drive.mount("/content/drive")

    import os, urllib.request
    os.environ["OKAPI_YT_SOURCES"] = "<liens des vidéos du locuteur consentant>"
    os.environ["OKAPI_SPEAKER"] = "podcast_ln"
    exec(urllib.request.urlopen(
        "https://raw.githubusercontent.com/PascalMTK/OkapiAI/dev/tools/kaggle/train_youtube_colab.py"
    ).read().decode())

Puis, dans le notebook serveur vocal (`asr_kaggle.py`), monter Drive et ajouter :
    os.environ["OKAPI_TTS_LN_COQUI"] = "/content/drive/MyDrive/OkapiAI/voix-podcast_ln"
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path

BRANCH = os.getenv("OKAPI_BRANCH", "dev")
REPO = "https://github.com/PascalMTK/OkapiAI.git"
SOURCES = [s.strip() for s in re.split(r"[\s,]+", os.getenv("OKAPI_YT_SOURCES", "").strip()) if s.strip()]
SPEAKER = re.sub(r"[^a-zA-Z0-9_-]", "_", os.getenv("OKAPI_SPEAKER", "podcast_ln").strip() or "podcast_ln")
MAX_VIDEOS = int(os.getenv("OKAPI_MAX_VIDEOS", "20"))
TARGET_MIN = float(os.getenv("OKAPI_TARGET_MIN", "45"))       # objectif d'audio lingala propre (minutes)
MIN_KEEP_MIN = float(os.getenv("OKAPI_MIN_KEEP_MIN", "6"))    # minimum requis avant de lancer l'entraînement
MIN_CONF = float(os.getenv("OKAPI_MIN_CONF", "0.78"))         # confiance minimale MMS lingala
MIN_LN_RATIO = float(os.getenv("OKAPI_MIN_LN_RATIO", "0.35")) # part minimale de mots lingala connus
SINGLE_SPEAKER = os.getenv("OKAPI_SINGLE_SPEAKER", "1") != "0"
SPK_SIM = float(os.getenv("OKAPI_SPK_SIM", "0.78"))           # similarité cosinus minimale avec la voix principale
DENOISE = os.getenv("OKAPI_DENOISE", "0") == "1"              # 1 = séparation voix/musique (Demucs, plus lent)
EPOCHS = int(os.getenv("OKAPI_EPOCHS", "70"))
BATCH = int(os.getenv("OKAPI_BATCH", "16"))
LR = os.getenv("OKAPI_LR", "2e-5")
SAVE_STEP = int(os.getenv("OKAPI_SAVE_STEP", "100"))
KEEP = int(os.getenv("OKAPI_KEEP", "15"))

ROOT = Path(os.getenv("OKAPI_WORK_ROOT", "/content/OkapiAI"))
WORK = Path(os.getenv("OKAPI_YT_WORK", f"/content/yt-{SPEAKER}"))
DRIVE_DEFAULT = Path("/content/drive/MyDrive/OkapiAI") / f"voix-{SPEAKER}"
SAVE_DIR = Path(os.getenv("OKAPI_SAVE_DIR") or (
    str(DRIVE_DEFAULT) if Path("/content/drive/MyDrive").is_dir() else f"/content/voix-{SPEAKER}-out"
))
T0 = time.time()


def log(*args):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *args, flush=True)


def sh(cmd, check=True, **kw):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, **kw)


def plain(text: str) -> str:
    t = text.lower().replace("ɛ", "e").replace("ε", "e").replace("ɔ", "o").replace("’", "'")
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z' ]", " ", t)


def load_lingala_vocab(root: Path) -> set[str]:
    """Charge un large vocabulaire lingala connu depuis les fichiers versionnés du dépôt."""
    vocab: set[str] = {
        "mbote", "malamu", "mingi", "mpenza", "ngai", "naye", "yango", "ozali", "nazali", "azali",
        "tozali", "bozali", "bazali", "ndenge", "nini", "lelo", "lobi", "awa", "kuna", "wana",
        "te", "mpe", "kasi", "po", "mpo", "na", "ya", "oyo", "bato", "moto", "mwana", "mama",
        "tata", "ndeko", "mboka", "kinshasa", "lingala", "koloba", "kosala", "kokende", "koya",
        "koyeba", "komona", "koyoka", "kolinga", "ezali", "ezalaki", "ekozala", "soki", "lokola",
        "sikoyo", "kaka", "ata", "nde", "lisusu", "nionso", "nyonso", "mobimba", "tango", "ntango",
        "mokolo", "mbula", "sanza", "mpamba", "makambo", "likambo", "ndako", "mosala", "mbongo",
        "nzambe", "eloko", "biloko", "esika", "bisika", "ndenge", "bongo", "boni", "wapi",
    }
    for rel, fields in (
        ("dataset/knowledge/lexique_wikipedia.jsonl", ("lingala",)),
        ("dataset/sources/lrsc/metadata.jsonl", ("lingala",)),
        ("dataset/sources/peace_corps/phrases_ln.jsonl", ("lingala", "text")),
        ("dataset/sources/kaikki/kaikki.org-dictionary-Lingala.jsonl", ("word",)),
    ):
        p = root / rel
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            for f in fields:
                val = obj.get(f)
                if isinstance(val, str):
                    for w in plain(val).split():
                        if len(w) >= 2:
                            vocab.add(w)
    return vocab


def resolve_urls(sources: list[str], max_videos: int) -> list[str]:
    """Transforme les liens vidéo / ID de chaîne en liste d'URLs vidéo YouTube."""
    urls: list[str] = []
    seen: set[str] = set()
    for src in sources:
        if re.fullmatch(r"UC[A-Za-z0-9_-]{20,}", src):
            src = f"https://www.youtube.com/channel/{src}/videos"
        elif re.fullmatch(r"[A-Za-z0-9_-]{11}", src):
            src = f"https://www.youtube.com/watch?v={src}"
        elif "youtu.be/" in src:
            vid = src.split("youtu.be/", 1)[1].split("?", 1)[0].split("/", 1)[0]
            src = f"https://www.youtube.com/watch?v={vid}"
        elif "/shorts/" in src:
            vid = src.split("/shorts/", 1)[1].split("?", 1)[0].split("/", 1)[0]
            src = f"https://www.youtube.com/watch?v={vid}"

        is_list = any(k in src for k in ("/channel/", "/@", "/c/", "/user/", "playlist?list="))
        if not is_list:
            if src not in seen:
                seen.add(src)
                urls.append(src)
            continue

        log(f"Exploration de la chaîne / playlist : {src}")
        res = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--flat-playlist", "--dump-json",
             "--playlist-end", str(max_videos * 3), src],
            capture_output=True, text=True, check=False,
        )
        for line in res.stdout.splitlines():
            if not line.strip():
                continue
            try:
                info = json.loads(line)
            except Exception:
                continue
            vid = info.get("id")
            dur = info.get("duration") or 0
            # Évite les Shorts très courts (< 45 s) et les lives très longs (> 4 h)
            if not vid or (dur and (dur < 45 or dur > 14400)):
                continue
            u = f"https://www.youtube.com/watch?v={vid}"
            if u not in seen:
                seen.add(u)
                urls.append(u)
            if len(urls) >= max_videos:
                break
    return urls[:max_videos]


def download_one(url: str, raw_dir: Path) -> Path | None:
    """Télécharge l'audio d'une seule vidéo en WAV 22 050 Hz mono."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    before = set(raw_dir.glob("*.wav"))
    out_tmpl = str(raw_dir / "%(id)s.%(ext)s")
    for extra in ([], ["--extractor-args", "youtube:player_client=android,web"]):
        cmd = [
            sys.executable, "-m", "yt_dlp",
            *extra,
            "-f", "bestaudio/best", "-x", "--audio-format", "wav",
            "--postprocessor-args", "ffmpeg:-ac 1 -ar 22050 -sample_fmt s16",
            "--no-playlist", "--no-progress", "-o", out_tmpl, url,
        ]
        res = sh(cmd, check=False)
        if res.returncode == 0:
            break
    after = sorted(set(raw_dir.glob("*.wav")) - before)
    if after:
        return after[0]
    m = re.search(r"v=([A-Za-z0-9_-]{11})", url)
    if m and (raw_dir / f"{m.group(1)}.wav").exists():
        return raw_dir / f"{m.group(1)}.wav"
    return None


def patch_train_voice(root: Path) -> None:
    """Garantit le nettoyage des champs speakers_file/num_speakers d'OpenBible dans train_voice.py."""
    tv = root / "tools" / "train_voice.py"
    if not tv.is_file():
        return
    txt = tv.read_text(encoding="utf-8")
    if "config.speakers_file = None" in txt:
        return
    needle = "    config.load_json(cfg_path)\n"
    if needle in txt:
        patch = (
            needle
            + "    config.speakers_file = None\n"
            + "    config.model_args.speakers_file = None\n"
            + "    config.num_speakers = 0\n"
            + "    config.model_args.num_speakers = 0\n"
            + "    config.use_speaker_embedding = False\n"
            + "    config.model_args.use_speaker_embedding = False\n"
        )
        tv.write_text(txt.replace(needle, patch, 1), encoding="utf-8")


def segment_one_vad(wav_path: Path, seg_dir: Path, vad_model, get_speech_timestamps, remaining_s: float) -> list[dict]:
    """Découpe un fichier audio en segments de parole propres (1.8 s à 11.0 s) avec Silero VAD."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    seg_dir.mkdir(parents=True, exist_ok=True)
    segments: list[dict] = []
    total_s = 0.0
    audio22, sr = sf.read(str(wav_path), dtype="float32")
    if audio22.ndim > 1:
        audio22 = audio22.mean(axis=1)
    if sr != 22050:
        audio22 = torchaudio.functional.resample(torch.from_numpy(audio22), sr, 22050).numpy()
        sr = 22050
    audio16 = torchaudio.functional.resample(torch.from_numpy(audio22), 22050, 16000)
    ts = get_speech_timestamps(
        audio16, vad_model, sampling_rate=16000,
        threshold=0.5, min_speech_duration_ms=900, min_silence_duration_ms=450,
        speech_pad_ms=120,
    )
    grouped: list[tuple[float, float]] = []
    for item in ts:
        a, b = item["start"] / 16000.0, item["end"] / 16000.0
        if grouped and (a - grouped[-1][1]) <= 0.65 and (b - grouped[-1][0]) <= 10.5:
            grouped[-1] = (grouped[-1][0], b)
        else:
            grouped.append((a, b))

    idx = 0
    for a, b in grouped:
        dur = b - a
        if dur < 1.8 or dur > 11.2:
            continue
        chunk = audio22[int(a * sr):int(b * sr)]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        if rms < 0.008:
            continue
        idx += 1
        uid = f"{wav_path.stem}_{idx:04d}"
        out_wav = seg_dir / f"{uid}.wav"
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes((np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        segments.append({"uid": uid, "path": str(out_wav), "dur": round(dur, 2), "video": wav_path.stem})
        total_s += dur
        if total_s >= remaining_s:
            break
    return segments


def filter_dominant_speaker(segments: list[dict], sim_thresh: float) -> list[dict]:
    """Garde uniquement les segments de la voix la plus présente (empreintes WavLM)."""
    if len(segments) < 10:
        return segments
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    log("Filtrage mono-locuteur (WavLM x-vector)…")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "microsoft/wavlm-base-plus-sv"
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    sv = AutoModelForAudioXVector.from_pretrained(model_id).to(dev).eval()

    embs = []
    valid = []
    for seg in segments:
        wav, sr = sf.read(seg["path"], dtype="float32")
        wav16 = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()[: 16000 * 8]
        inp = fe(wav16, sampling_rate=16000, return_tensors="pt").to(dev)
        with torch.inference_mode():
            e = sv(**inp).embeddings[0].float().cpu().numpy()
        norm = float(np.linalg.norm(e))
        if norm > 1e-6:
            embs.append(e / norm)
            valid.append(seg)
    del sv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not embs:
        return segments

    mat = np.stack(embs)
    sims = mat @ mat.T
    # Le locuteur dominant est le centroïde ayant le plus de voisins proches (>= sim_thresh)
    counts = (sims >= sim_thresh).sum(axis=1)
    medoid = int(np.argmax(counts))
    cluster_mask = sims[medoid] >= sim_thresh
    centroid = mat[cluster_mask].mean(axis=0)
    centroid /= max(1e-6, float(np.linalg.norm(centroid)))
    scores = mat @ centroid
    kept = [seg for seg, sc in zip(valid, scores) if sc >= sim_thresh]
    kept_min = sum(s["dur"] for s in kept) / 60.0
    log(f"Voix principale : {len(kept)}/{len(valid)} segments gardés ({kept_min:.1f} min, seuil={sim_thresh:.2f})")
    return kept


def filter_and_transcribe_lingala(segments: list[dict], vocab: set[str], target_min: float) -> list[dict]:
    """Transcrit avec MMS (lin vs fra) et ne garde que le lingala clair et bien articulé."""
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    sys.path.insert(0, str(ROOT / "tools"))
    from train_voice import clean_text

    log("Tri français/lingala + transcription MMS (facebook/mms-1b-all)…")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="lin")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="lin", ignore_mismatched_sizes=True)
    model = model.to(dev, dtype).eval()

    def run_current(audio16) -> tuple[str, float]:
        inp = proc(audio16, sampling_rate=16000, return_tensors="pt").input_values.to(dev, dtype)
        with torch.inference_mode():
            probs = model(inp).logits[0].float().softmax(-1)
        ids = probs.argmax(-1)
        speech = ids != proc.tokenizer.pad_token_id
        conf = float(probs.max(-1).values[speech].mean()) if speech.any() else 0.0
        return proc.decode(ids).strip(), conf

    # Passe 1 : adaptateur lingala (chargé une seule fois)
    proc.tokenizer.set_target_lang("lin")
    model.load_adapter("lin")
    cands: list[tuple[dict, object]] = []
    cand_s = 0.0
    for i, seg in enumerate(segments, 1):
        wav, sr = sf.read(seg["path"], dtype="float32")
        audio16 = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
        txt_ln, conf_ln = run_current(audio16)
        if conf_ln < MIN_CONF:
            continue
        cleaned = clean_text(txt_ln)
        if not cleaned or len(cleaned) < 15:
            continue
        cps = len(cleaned) / max(0.5, seg["dur"])
        if cps < 5.0 or cps > 24.0:
            continue
        words = [w for w in cleaned.split() if len(w) >= 2]
        if len(words) < 3:
            continue
        ln_ratio = sum(1 for w in words if w in vocab) / len(words)
        if ln_ratio < MIN_LN_RATIO:
            continue
        cands.append(({**seg, "text": cleaned, "conf_ln": round(conf_ln, 3), "ln_ratio": round(ln_ratio, 2)}, audio16))
        cand_s += seg["dur"]
        if len(cands) % 25 == 0:
            log(f"  Passe lingala : {len(cands)} candidats ({cand_s / 60:.1f} min) sur {i}/{len(segments)}")
        if cand_s / 60.0 >= target_min * 1.2:
            break

    # Passe 2 : adaptateur français (chargé une seule fois) pour écarter les phrases purement françaises
    proc.tokenizer.set_target_lang("fra")
    model.load_adapter("fra")
    kept: list[dict] = []
    kept_s = 0.0
    for seg_out, audio16 in cands:
        _, conf_fr = run_current(audio16)
        if conf_fr > seg_out["conf_ln"] + 0.04 and seg_out["ln_ratio"] < 0.55:
            continue
        seg_out["conf_fr"] = round(conf_fr, 3)
        kept.append(seg_out)
        kept_s += seg_out["dur"]
        if kept_s / 60.0 >= target_min:
            break

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"Filtrage lingala terminé : {len(kept)} phrases retenues ({kept_s / 60:.1f} min propres)")
    for ex in kept[:5]:
        log(f"  ex [{ex['dur']}s, conf={ex['conf_ln']}, ln={ex['ln_ratio']}] : « {ex['text']} »")
    return kept


def main():
    if not SOURCES:
        sys.exit('Définis OKAPI_YT_SOURCES (un ou plusieurs liens YouTube ou un ID de chaîne UC…).')

    log(f"Pipeline YouTube -> voix lingala : speaker={SPEAKER}, sources={SOURCES}")
    log(f"Sauvegarde finale : {SAVE_DIR}")
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

    log("1/6 Installation des dépendances (yt-dlp, coqui-tts, soundfile)…")
    sh([sys.executable, "-m", "pip", "install", "-q", "-U", "yt-dlp"])
    import importlib.util
    need = [p for p, m in (("coqui-tts", "TTS"), ("soundfile", "soundfile"), ("imageio-ffmpeg", "imageio_ffmpeg"))
            if importlib.util.find_spec(m) is None]
    if DENOISE and importlib.util.find_spec("demucs") is None:
        need.append("demucs")
    if need:
        sh([sys.executable, "-m", "pip", "install", "-q", *need])

    if (ROOT / ".git").is_dir():
        sh(["git", "-C", str(ROOT), "fetch", "origin", BRANCH])
        sh(["git", "-C", str(ROOT), "checkout", BRANCH])
        sh(["git", "-C", str(ROOT), "pull", "--ff-only", "origin", BRANCH])
    else:
        sh(["git", "clone", "--depth", "1", "-b", BRANCH, REPO, str(ROOT)])

    patch_train_voice(ROOT)

    log("2/6 Résolution de la chaîne / vidéos YouTube…")
    urls = resolve_urls(SOURCES, MAX_VIDEOS)
    if not urls:
        sys.exit("Aucune vidéo exploitable trouvée dans OKAPI_YT_SOURCES.")
    log(f"{len(urls)} vidéo(s) trouvée(s) : {urls}")

    log("3/6 Téléchargement + découpage Silero VAD (vidéo par vidéo pour économiser le disque)…")
    import torch
    vad_model, vad_utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
    get_speech_timestamps = vad_utils[0]
    max_raw_s = max(90.0, TARGET_MIN * 2.8) * 60.0
    segments: list[dict] = []
    raw_s = 0.0
    for i, url in enumerate(urls, 1):
        if raw_s >= max_raw_s:
            break
        log(f"  Vidéo ({i}/{len(urls)}) : {url}")
        wav_path = download_one(url, WORK / "raw")
        if wav_path is None:
            log(f"  Attention : échec yt-dlp sur {url}, ignorée.")
            continue
        target_wav = wav_path
        if DENOISE:
            sh([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                "-o", str(WORK / "demucs_tmp"), str(wav_path)])
            voc = WORK / "demucs_tmp" / "htdemucs" / wav_path.stem / "vocals.wav"
            target_wav = WORK / "vocals" / wav_path.name
            target_wav.parent.mkdir(parents=True, exist_ok=True)
            sh(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(voc),
                "-ac", "1", "-ar", "22050", "-sample_fmt", "s16", str(target_wav)])
            shutil.rmtree(WORK / "demucs_tmp", ignore_errors=True)
        got = segment_one_vad(target_wav, WORK / "segments", vad_model, get_speech_timestamps, max_raw_s - raw_s)
        seg_s = sum(s["dur"] for s in got)
        segments.extend(got)
        raw_s += seg_s
        log(f"  -> +{len(got)} segments ({seg_s / 60:.1f} min) | total brut : {raw_s / 60:.1f} min")
        # Libère l'audio brut immédiatement pour ne pas saturer le disque Colab
        wav_path.unlink(missing_ok=True)
        if target_wav != wav_path:
            target_wav.unlink(missing_ok=True)
    if not segments:
        sys.exit("Aucun segment de parole extrait (YouTube a peut-être bloqué l'IP Colab ou vidéos privées).")
    if SINGLE_SPEAKER:
        segments = filter_dominant_speaker(segments, SPK_SIM)

    log("4/6 Tri lingala / français + transcription MMS…")
    vocab = load_lingala_vocab(ROOT)
    log(f"Vocabulaire lingala chargé : {len(vocab)} mots")
    kept = filter_and_transcribe_lingala(segments, vocab, TARGET_MIN)
    kept_min = sum(k["dur"] for k in kept) / 60.0
    if kept_min < MIN_KEEP_MIN:
        sys.exit(
            f"Seulement {kept_min:.1f} min de lingala propre retenues (minimum {MIN_KEEP_MIN:.0f} min). "
            "Ajoute d'autres vidéos de la même voix, ou baisse OKAPI_MIN_CONF / OKAPI_MIN_LN_RATIO."
        )

    # Écriture du dataset LJSpeech attendu par tools/train_voice.py
    data_dir = ROOT / "backend" / "models" / f"voix-{SPEAKER}" / "data"
    wavs_dir = data_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for k in kept:
        dst = wavs_dir / f"{k['uid']}.wav"
        shutil.copy2(k["path"], dst)
        lines.append(f"{k['uid']}|{k['text']}|{k['text']}")
    (data_dir / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (WORK / "kept_clips.jsonl").write_text(
        "\n".join(json.dumps(k, ensure_ascii=False) for k in kept) + "\n", encoding="utf-8"
    )
    log(f"Dataset prêt : {len(lines)} phrases ({kept_min:.1f} min) -> {data_dir}")

    log(f"5/6 Affinage VITS ({EPOCHS} époques, batch={BATCH}, lr={LR})…")
    py = [sys.executable, "tools/train_voice.py"]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    sh(py + ["train", "--speaker", SPEAKER, "--epochs", str(EPOCHS), "--batch", str(BATCH),
             "--lr", LR, "--save-step", str(SAVE_STEP), "--keep", str(KEEP)], cwd=ROOT, env=env)

    log("6/6 Validation ASR (MMS lingala) + génération d'échantillons…")
    sh(py + ["check", "--speaker", SPEAKER, "--asr", "local", "--pick", "best", "--wide", "30"], cwd=ROOT, env=env)
    sh(py + ["sample", "--speaker", SPEAKER], cwd=ROOT, env=env)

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
    if (WORK / "kept_clips.jsonl").exists():
        shutil.copy2(WORK / "kept_clips.jsonl", SAVE_DIR / "kept_clips.jsonl")
        copied.append("kept_clips.jsonl")
    sample_dir = ROOT / "comparaison-voix"
    if sample_dir.is_dir():
        for wav in sorted(sample_dir.glob(f"*{SPEAKER}.wav")):
            shutil.copy2(wav, SAVE_DIR / wav.name)
            copied.append(wav.name)

    log(f"Terminé ! Fichiers sauvegardés dans {SAVE_DIR} : {', '.join(copied)}")
    if (SAVE_DIR / "check.json").exists():
        log("Scores CER (lettres mal comprises) :", (SAVE_DIR / "check.json").read_text(encoding="utf-8"))
    if (SAVE_DIR / "approved_model.pth").exists():
        log("Pour utiliser cette voix dans le serveur Colab (asr_kaggle.py), ajoute :")
        log(f'  os.environ["OKAPI_TTS_LN_COQUI"] = "{SAVE_DIR}"')
    else:
        log("Attention : aucune sauvegarde sous 12% de CER (vérifie check.json et les échantillons WAV).")


if __name__ == "__main__":
    main()
