"""Affine la voix lingala VITS (Open Bible) sur un locuteur du corpus LRSC.

Usage (avec un Python où `coqui-tts` est installé, voir le README) :
  python tools/train_voice.py prepare --speaker florent     # prépare les données
  python tools/train_voice.py train   --speaker florent     # affinage (plusieurs heures, GPU conseillé)
  python tools/train_voice.py check   --speaker florent     # valide la voix (backend lancé)
  python tools/train_voice.py sample  --speaker florent     # génère des phrases de test
  python tools/train_voice.py train   --speaker florent --fp16 --epochs 30   # rapide (carte 4 Go)
  python tools/train_voice.py prepare --speaker kikongo-<compte>   # phrases lues sur /enregistrer.html
  python tools/train_voice.py prepare --speaker lingala-tous   # tous les locuteurs LRSC (sans le test)

Données  : dataset/sources/lrsc/  (CC BY 4.0) -> backend/models/voix-<speaker>/data/
           wavs/<id>.wav (22 050 Hz mono, silences coupés) + metadata.csv (format LJSpeech)
Départ   : multilingual-tts/VITS-OpenBible-Lingala (CC BY-SA 4.0)
Résultat : backend/models/voix-<speaker>/run-*/checkpoint_*.pth ; `check` fait écouter chacun par
           la reconnaissance vocale et copie le meilleur compréhensible dans approved_model.pth,
           la seule voix affinée que sert tools/voice_server.py (sinon : la voix d'origine).
"""
import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
LRSC = ROOT / "dataset" / "sources" / "lrsc"
BASE_REPO = "multilingual-tts/VITS-OpenBible-Lingala"
RATE = 22050
CHARS = set("abcdefghijklmnoprstuvwyz")
TEST_SENTENCES = [
    "mbote mingi ngai nazali malamu mpe yo ozali ndenge nini lelo",
    "na kinshasa bato balingaka fufu mingi elongo na madesu",
    "kombo na ngai okapiai nazali mosungi na yo ya lingala",
]
# Voix entraînables : locuteur -> langue. « tshiluba » = voix tshiluba (corpus abdouaziz/tshiluba)
LANG_OF = {"tshiluba": "lua"}
# « lingala-tous » = les 31 locuteurs LRSC ensemble : apprend le lingala parlé avant d'affiner un locuteur
#   prepare --speaker lingala-tous ; train --speaker lingala-tous ; puis train --speaker florent --from <ckpt>
ALL_LN = "lingala-tous"
SENTENCES = {
    "ln": TEST_SENTENCES,
    "lua": ["moyo webe udi muimpe ndi muimpe tuasakidila bikole",
            "muana wanyi udi kuenda ku kalasa lelu",
            "dina dianyi ndi okapiai ndi musue kukuambuluisha"],
    "kg": ["mbote na nge nge ke mbote", "mono ke zola kusumba madia na zandu",
           "bana ke kwenda na kalasi konso kilumbu"],
}
CHECK_EXTRA = {
    "ln": ["lobi tokokende na zando kosomba mbisi mpe pondu", "mama azali kolamba bilei na ndako",
           "olingi tosolola likambo nini lelo"],
    "lua": ["shala bimpe tuamonangana", "ndi musue kulonga tshiluba", "bantu ba bungi badi mu nzubu"],
    "kg": ["mama ke lamba madia na nzo", "beto ke kwenda na bwala mbasi", "nge ke sala nki bubu yai"],
}
TSHILUBA_VOIX = Path(os.getenv("OKAPI_TSHILUBA_VOIX", "D:/okapi-data/tshiluba-voix")) / "data"


KG = "kikongo-"          # « kikongo-<compte> » : phrases lues sur la page /enregistrer.html


def lang_of(speaker: str) -> str:
    if speaker.startswith(KG):
        return "kg"
    return LANG_OF.get(speaker, "ln")


# Pendant un entraînement, ce fichier dit au site (backend, voice_server) de laisser la carte graphique
# (4 Go) : leurs modèles passent sur le processeur, puis reviennent. Même chemin que app/services/gpu.py.
TRAINING_FLAG = ROOT / "backend" / "models" / "entrainement-en-cours.json"


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259    # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def training_active() -> bool:
    try:
        return _alive(int(json.loads(TRAINING_FLAG.read_text(encoding="utf-8"))["pid"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False


@contextlib.contextmanager
def gpu_for_training(speaker: str, wait_s: float = 20.0):
    """Annonce l'entraînement, laisse ~20 s aux serveurs pour libérer la carte, nettoie à la fin."""
    TRAINING_FLAG.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_FLAG.write_text(json.dumps({"pid": os.getpid(), "speaker": speaker,
                                         "since": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")
    print(f"Carte graphique demandée au site ({wait_s:.0f} s)…", flush=True)
    time.sleep(wait_s)
    try:
        yield
    finally:
        try:
            TRAINING_FLAG.unlink()
        except OSError:
            pass


def out_dir(speaker: str) -> Path:
    return ROOT / "backend" / "models" / f"voix-{speaker}"


def clean_text(text: str) -> str | None:
    """Même préparation que la voix du serveur : sans tons, ɛ/ε->e, ɔ->o ; None si inutilisable."""
    t = text.lower().replace("ɛ", "e").replace("ε", "e").replace("ɔ", "o").replace("’", "'")
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    t = t.replace("x", "ks").replace("q", "k")
    t = re.sub(r"[^a-z' ,.?!-]", " ", t) if not re.search(r"\d", t) else None
    if t is None:
        return None
    t = " ".join(t.split())
    letters = {c for c in t if c.isalpha()}
    return t if t and letters <= CHARS else None


_ALIGNER = None


def split_long(wav_path: Path, text: str, max_s: float = 12.0, min_s: float = 1.0) -> list:
    """Coupe un enregistrement trop long pour la carte (> 12 s) en morceaux d'au plus 12 s.

    L'aligneur MMS (torchaudio MMS_FA, alphabet latin, toutes langues) place chaque mot dans le
    temps ; on coupe entre deux mots, après une ponctuation ou une pause, au milieu du silence.
    Renvoie [(début_s, fin_s, texte, score)] ; [] si aucun découpage propre n'est possible.
    Le score (probabilité moyenne des lettres alignées) sert à écarter les alignements douteux."""
    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA
    global _ALIGNER
    if _ALIGNER is None:
        dev = "cuda" if torch.cuda.is_available() and not training_active() else "cpu"
        _ALIGNER = (MMS_FA.get_model(with_star=False).to(dev), MMS_FA.get_tokenizer(), MMS_FA.get_aligner(), dev)
    model, tokenizer, aligner, dev = _ALIGNER
    wav, sr = torchaudio.load(str(wav_path))
    total = wav.shape[1] / sr
    w16 = torchaudio.functional.resample(wav, sr, MMS_FA.sample_rate)
    words = text.split()
    keys = [re.sub(r"[^a-z']", "", w) for w in words]
    idx = [i for i, k in enumerate(keys) if k]          # les mots sans lettre (« - ») suivent le précédent
    with torch.inference_mode():
        emission, _ = model(w16.to(dev))
        spans = aligner(emission[0], tokenizer([keys[i] for i in idx]))
    sec = w16.shape[1] / emission.shape[1] / MMS_FA.sample_rate
    start = {i: s[0].start * sec for i, s in zip(idx, spans)}
    end = {i: s[-1].end * sec for i, s in zip(idx, spans)}
    score = float(sum(t.score * len(t) for s in spans for t in s) / max(1, sum(len(t) for s in spans for t in s)))
    # coupures possibles : après un mot aligné suivi d'un autre mot aligné, si ponctuation ou pause
    cuts = []
    for a, b in zip(idx, idx[1:]):
        gap = start[b] - end[a]
        if re.search(r"[,.?!]$", words[b - 1]) or gap >= 0.25:
            cuts.append(((end[a] + start[b]) / 2, b))
    pieces, t0, w0 = [], 0.0, 0
    while total - t0 > max_s:
        ok = [c for c in cuts if min_s <= c[0] - t0 <= max_s and c[1] > w0]
        if not ok:
            return []
        t, w = ok[-1]                                    # le morceau le plus long possible
        pieces.append((t0, t, " ".join(words[w0:w])))
        t0, w0 = t, w
    if total - t0 < min_s:
        return []
    pieces.append((t0, total, " ".join(words[w0:])))
    return [(a, b, re.sub(r"[ ,-]+$", "", txt), score) for a, b, txt in pieces]


SPLIT_MAX_CER = 0.15   # un morceau coupé n'est gardé que si la reconnaissance y retrouve son texte


def _split_and_keep(src: Path, uid: str, text: str, wavs: Path, speaker: str) -> list:
    """Découpe src (split_long), écrit les morceaux <uid>_<k>.wav et ne garde que ceux que la
    reconnaissance vocale comprend (preuve que la coupure tombe au bon endroit). Mémorisé dans
    <uid>.split.json : une nouvelle préparation ne refait ni l'alignement ni l'écoute."""
    import torchaudio
    memo = wavs / f"{uid}.split.json"
    if memo.exists():
        return [tuple(x) for x in json.loads(memo.read_text(encoding="utf-8"))]
    kept = []
    pieces = split_long(src, text)
    if pieces:
        wav, sr = torchaudio.load(str(src))
        for k, (t0, t1, ptext, _) in enumerate(pieces):
            p = wavs / f"{uid}_{k}.wav"
            torchaudio.save(str(p), wav[:, int(t0 * sr):int(t1 * sr)], sr, encoding="PCM_S", bits_per_sample=16)
            try:
                err = _cer(ptext, _asr(p.read_bytes(), lang_of(speaker)))
            except Exception as e:      # reconnaissance indisponible : on ne garde rien sans preuve
                print(f"  {p.name} : écoute impossible ({e})", flush=True)
                err = 1.0
            if err <= SPLIT_MAX_CER:
                kept.append((p.stem, ptext, t1 - t0))
            else:
                p.unlink()
    memo.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
    print(f"  {uid} : {len(pieces)} morceaux, {len(kept)} gardés", flush=True)
    return kept


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def prepare_parquet(speaker: str, max_clips: int) -> None:
    """Voix tshiluba : enregistrements du corpus abdouaziz/tshiluba (fichiers parquet), un seul lecteur."""
    import wave
    import pyarrow.parquet as pq
    data = out_dir(speaker) / "data"
    (data / "wavs").mkdir(parents=True, exist_ok=True)
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse,"
            "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse")
    lines, skipped, seconds = [], 0, 0.0
    files = sorted(TSHILUBA_VOIX.glob("*.parquet"))
    if not files:
        sys.exit(f"Aucun fichier parquet dans {TSHILUBA_VOIX}")
    def rows_of(f):  # par petits paquets : un fichier entier ne tient pas toujours en mémoire
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16):
            yield from batch.to_pylist()

    for f in files:
        for i, row in enumerate(rows_of(f)):
            if len(lines) >= max_clips:
                break
            text = clean_text(row.get("transcription") or "")
            audio = (row.get("audio") or {}).get("bytes")
            # Un seul lecteur : les fichiers « Line-*.wav » (voix d'homme régulière, 44-48 kHz) ;
            # les clips Common Voice (« common_voice_lua_* ») mélangent beaucoup de voix.
            if not str((row.get("audio") or {}).get("path") or "").startswith("Line-"):
                continue
            if not text or not audio:
                skipped += 1
                continue
            uid = f"{f.stem.split('-')[0]}_{i:05d}"
            dst = data / "wavs" / f"{uid}.wav"
            if not dst.exists():
                subprocess.run([ffmpeg(), "-nostdin", "-loglevel", "error", "-y", "-i", "-", "-af", trim, "-ac", "1",
                                "-ar", str(RATE), "-sample_fmt", "s16", str(dst)], input=audio, check=True)
            with wave.open(str(dst)) as w:
                dur = w.getnframes() / w.getframerate()
            if dur > 12:                  # trop long pour la carte de 4 Go : coupé en morceaux
                got = _split_and_keep(dst, uid, text, data / "wavs", speaker)
                skipped += not got
                for puid, ptext, pdur in got:
                    seconds += pdur
                    lines.append(f"{puid}|{ptext}|{ptext}")
                continue
            if dur < 0.8:
                skipped += 1
                continue
            seconds += dur
            lines.append(f"{uid}|{text}|{text}")
    (data / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{speaker} : {len(lines)} phrases, {seconds / 60:.1f} min ({skipped} écartées) -> {data}")


def lectures_of(speaker: str, db: Optional[Path] = None) -> list[tuple[Path, str]]:
    """[(wav, texte)] lus par un compte, seulement s'il a accepté une voix de synthèse (voice_consent)."""
    import sqlite3
    data = Path(os.getenv("OKAPI_DATA_DIR", ROOT / "backend" / "data"))
    con = sqlite3.connect(f"{(db or data / 'okapiai.db').resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT l.audio_path, l.text FROM lectures l JOIN users u ON u.id = l.user_id WHERE u.username = ? "
            "AND l.lang = 'kg' AND l.audio_path IS NOT NULL AND l.voice_consent ORDER BY l.id",
            (speaker[len(KG):],)).fetchall()
    finally:
        con.close()
    return [(data / "lectures" / a, t) for a, t in rows]


def prepare(speaker: str, max_clips: int = 100000) -> None:
    if lang_of(speaker) == "lua":
        return prepare_parquet(speaker, max_clips)
    if lang_of(speaker) == "kg":
        return prepare_files(speaker, lectures_of(speaker)[:max_clips])
    rows = [json.loads(l) for l in (LRSC / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if speaker == ALL_LN:   # toutes les voix LRSC, sans le test (gardé pour juger les voix : check --wide)
        rows = [r for r in rows if r.get("split") != "test"]
    else:
        rows = [r for r in rows if r["speaker_id"] == speaker]
    prepare_files(speaker, [(ROOT / "dataset" / r["audio"], r["lingala"]) for r in rows])


def prepare_files(speaker: str, files: list[tuple[Path, str]]) -> None:
    """Écrit data/wavs et metadata.csv à partir de fichiers audio et de leur texte."""
    if not files:
        sys.exit(f"Aucun enregistrement pour {speaker}")
    data = out_dir(speaker) / "data"
    (data / "wavs").mkdir(parents=True, exist_ok=True)
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse,"
            "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse")
    lines, skipped, seconds = [], 0, 0.0
    for src, raw_text in files:
        text = clean_text(raw_text)
        if not text or not src.exists():
            skipped += 1
            continue
        uid = src.stem
        dst = data / "wavs" / f"{uid}.wav"
        if not dst.exists():
            subprocess.run([ffmpeg(), "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-af", trim,
                            "-ac", "1", "-ar", str(RATE), "-sample_fmt", "s16", str(dst)], check=True)
        import wave
        with wave.open(str(dst)) as w:
            dur = w.getnframes() / w.getframerate()
        if dur < 0.8:
            skipped += 1
            continue
        seconds += dur
        lines.append(f"{uid}|{text}|{text}")
    (data / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{speaker} : {len(lines)} phrases, {seconds / 60:.1f} min ({skipped} écartées) -> {data}")


def base_files():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(BASE_REPO, "model_last.pth"), hf_hub_download(BASE_REPO, "config.json")


def train(speaker: str, epochs: int, batch: int, resume: bool = False, lr: float = 5e-5,
          freeze_text: Optional[bool] = None, fp16: bool = False, start_from: Optional[str] = None,
          save_step: int = 500, keep: int = 3) -> None:
    lang = lang_of(speaker)
    if freeze_text is None:   # nouvelle langue : le lecteur de texte doit apprendre ses sons
        freeze_text = lang == "ln"
    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.models.vits import Vits

    ckpt, cfg_path = base_files()
    if start_from:  # une sauvegarde précise
        ckpt = str(start_from)
        print(f"Reprise depuis {ckpt}", flush=True)
    elif resume:  # repart du meilleur modèle déjà affiné sur ce locuteur, au lieu de la voix Open Bible
        run = latest_run(speaker)
        saved = sorted(run.glob("checkpoint_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
        # la sauvegarde la plus récente : on poursuit là où l'entraînement s'est arrêté
        ckpt = str(saved[-1] if saved else run / "best_model.pth")
        print(f"Reprise depuis {ckpt}", flush=True)
    data = out_dir(speaker) / "data"
    config = VitsConfig()
    config.load_json(cfg_path)
    config.datasets = [BaseDatasetConfig(formatter="ljspeech", path=str(data), meta_file_train="metadata.csv",
                                         language=lang)]
    config.output_path = str(out_dir(speaker))
    config.run_name = f"run-{speaker}"
    config.batch_size, config.eval_batch_size = batch, batch
    config.epochs = epochs
    config.lr_gen = config.lr_disc = lr            # affinage : pas trop fort pour ne pas tout oublier
    config.run_eval = True
    config.test_delay_epochs = 0
    config.test_sentences = [[s] for s in SENTENCES[lang]]
    # Précision complète par défaut (en fp16, quelques pas partent en NaN) ; --fp16 est ~5x plus
    # rapide sur une carte de 4 Go, et les pas en NaN sont simplement ignorés.
    config.mixed_precision = fp16
    # Le lecteur de texte (encodeur) reste celui de la voix d'origine, qui articule bien le lingala :
    # seuls le timbre, le rythme et l'accent du locuteur s'apprennent. Sans ce gel, 24 min de
    # données suffisaient à rendre la voix à moitié incompréhensible (52 % de lettres fausses).
    config.model_args.freeze_encoder = freeze_text
    # Points de sauvegarde réguliers : `check` choisit celui qui se comprend le mieux
    config.print_step, config.save_step, config.save_n_checkpoints = 25, save_step, keep
    config.save_best_after = save_step
    config.num_loader_workers = config.num_eval_loader_workers = 0 if os.name == "nt" else 2
    config.max_audio_len = 12 * RATE                # évite de saturer les 4 Go de VRAM
    # en symboles (avec les « blancs » insérés entre les lettres) : les versets bibliques dépassent 400
    config.max_text_len = 1000                      # la config d'origine met None, refusé par coqui-tts 0.28
    config.dashboard_logger = "tensorboard"

    n = sum(1 for l in (data / "metadata.csv").read_text(encoding="utf-8").splitlines() if l.strip())
    train_samples, eval_samples = load_tts_samples(config, eval_split=True, eval_split_size=min(0.1, max(8, n // 50) / n))
    model = Vits(config)  # coqui-tts >= 0.25 : construit lui-même l'AudioProcessor et le tokenizer
    print(f"Affinage sur {len(train_samples)} phrases (+{len(eval_samples)} pour l'évaluation)", flush=True)
    trainer = Trainer(TrainerArgs(restore_path=ckpt), config, config.output_path, model=model,
                      train_samples=train_samples, eval_samples=eval_samples)
    if trainer.scaler is not None:
        # En fp16, le trainer partage UNE échelle entre le juge (discriminateur) et la voix
        # (générateur). La voix n'a des gradients finis qu'avec une échelle minuscule (~1e-8), qui
        # réduit à zéro ceux du juge ; une échelle >= 1 bloque au contraire la voix (tous ses pas
        # ignorés : une nuit entière sans un seul poids modifié). Une échelle par optimiseur.
        trainer.scaler = _PerOptimizerScaler(len(trainer.optimizer))
    trainer.fit()


class _PerOptimizerScaler:
    """Une GradScaler par optimiseur, utilisée dans l'ordre où le trainer les appelle :
    scale -> unscale_ -> step pour l'optimiseur 0, puis 1, ... ; update() après le dernier."""

    def __init__(self, n: int):
        import torch
        self.scalers = [torch.GradScaler("cuda") for _ in range(n)]
        self.cur, self.next = 0, 0

    def scale(self, loss):
        self.cur = self.next
        return self.scalers[self.cur].scale(loss)

    def unscale_(self, optimizer):
        return self.scalers[self.cur].unscale_(optimizer)

    def step(self, optimizer, *args, **kwargs):
        self.next = (self.cur + 1) % len(self.scalers)
        return self.scalers[self.cur].step(optimizer, *args, **kwargs)

    def update(self, new_scale=None):
        for s in self.scalers:
            s.update(new_scale)
        self.next = 0

    def get_scale(self):
        return self.scalers[self.cur].get_scale()

    def state_dict(self):   # sauvegardée avec le modèle : l'échelle de la voix
        return self.scalers[-1].state_dict()

    def load_state_dict(self, state):
        self.scalers[-1].load_state_dict(state)

    def is_enabled(self):
        return True


def latest_run(speaker: str) -> Path:
    runs = sorted(out_dir(speaker).glob(f"run-{speaker}-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit("Aucun entraînement trouvé : lancez d'abord « train ».")
    return runs[-1]


def sample(speaker: str) -> None:
    import numpy as np
    import torch
    from TTS.utils.synthesizer import Synthesizer
    run = latest_run(speaker)
    model = next((p for p in (run / "best_model.pth", *sorted(run.glob("checkpoint_*.pth"))) if p.exists()), None)
    if model is None:
        sys.exit(f"Pas encore de modèle sauvegardé dans {run}")
    synth = Synthesizer(tts_checkpoint=str(model), tts_config_path=str(run / "config.json"),
                        use_cuda=torch.cuda.is_available())
    dst = ROOT / "comparaison-voix"
    dst.mkdir(exist_ok=True)
    import wave
    for i, s in enumerate(SENTENCES[lang_of(speaker)], 1):
        wav = np.asarray(synth.tts(s, split_sentences=True), dtype=np.float32)
        with wave.open(str(dst / f"p{i}_florent.wav" if speaker == "florent" else dst / f"p{i}_{speaker}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(synth.output_sample_rate)
            w.writeframes((np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"Échantillons ({model.name}) -> {dst}")


MAX_CER = 0.12   # au-delà, la voix est jugée trop difficile à comprendre
ASR_URL = "http://127.0.0.1:8000/api/voice/transcribe"


_LOCAL_ASR = {}


def _local_asr(wav_bytes: bytes, lang: str) -> str:
    """Même reconnaissance que le site, chargée ici (Kaggle, ou backend arrêté) :
    MMS « lin » + adaptateur affiné pour le lingala, Whisper tshiluba pour le tshiluba."""
    import io
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, 16000).numpy()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if lang == "lua":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        if "lua" not in _LOCAL_ASR:
            local = ROOT / "backend" / "models" / "whisper-tshiluba"
            src = os.getenv("OKAPI_ASR_LUA_MODEL") or (str(local) if local.is_dir() else "abdouaziiz/tshiluba")
            _LOCAL_ASR["lua"] = (WhisperProcessor.from_pretrained(src),
                                 WhisperForConditionalGeneration.from_pretrained(src).to(dev).eval())
        proc, model = _LOCAL_ASR["lua"]
        feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        with torch.inference_mode():
            ids = model.generate(feats, language="fr", task="transcribe", max_new_tokens=200)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    if "ln" not in _LOCAL_ASR:
        local = ROOT / "backend" / "models" / "mms-1b-all"
        src = os.getenv("OKAPI_MMS_DIR") or (str(local) if (local / "model.safetensors").exists() else "facebook/mms-1b-all")
        proc = AutoProcessor.from_pretrained(src, target_lang="lin")
        model = Wav2Vec2ForCTC.from_pretrained(src, target_lang="lin", ignore_mismatched_sizes=True)
        adapter = ROOT / "backend" / "models" / "mms-lin-affine" / "adapter.lin.safetensors"
        if adapter.exists():
            from safetensors.torch import load_file
            model.load_state_dict({k: v.float() for k, v in load_file(str(adapter)).items()}, strict=False)
        _LOCAL_ASR["ln"] = (proc, model.to(dev).eval())
    proc, model = _LOCAL_ASR["ln"]
    x = proc(audio, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
    with torch.inference_mode():
        return proc.decode(model(x).logits[0].argmax(-1)).strip()


def _asr(wav_bytes: bytes, lang: str = "ln", how: str = "auto") -> str:
    """Ce que la reconnaissance vocale d'OkapiAI entend dans un WAV : celle du site (backend lancé)
    ou, si le site ne répond pas (ou --asr local), la même chargée dans ce processus."""
    if how == "local":
        return _local_asr(wav_bytes, lang)
    try:
        return _site_asr(wav_bytes, lang)
    except OSError:
        if how == "site":
            raise
        return _local_asr(wav_bytes, lang)


def _site_asr(wav_bytes: bytes, lang: str = "ln") -> str:
    import urllib.request
    import uuid
    b = uuid.uuid4().hex
    head = (f'--{b}\r\nContent-Disposition: form-data; name="lang"\r\n\r\n{lang}\r\n--{b}\r\n'
            'Content-Disposition: form-data; name="audio"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n')
    body = head.encode() + wav_bytes + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(ASR_URL, body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r).get("transcript") or ""


def _cer(ref: str, hyp: str) -> float:
    ref, hyp = ref.replace(" ", ""), (clean_text(hyp) or "").replace(" ", "")
    d = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, c in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != c))
    return d[-1] / len(ref)


def check(speaker: str, how: str = "auto", pick: str = "latest", also: Optional[list] = None,
          wide: int = 0, noise: Optional[float] = None, noise_dp: Optional[float] = None) -> None:
    """Fait écouter chaque sauvegarde du dernier entraînement par la reconnaissance vocale et
    valide la plus récente (--pick best : la mieux comprise) qui se comprend bien
    (approved_model.pth, servie par voice_server). --also : voix à noter pour comparer, sans les valider :
    une sauvegarde n'est alors validée que si elle fait mieux que chacune d'elles.
    --wide N : N phrases du corpus au lieu des 6 phrases fixes (bien plus fiable pour choisir) ;
    --noise / --noise-dp : les réglages du site (voice_server) pour juger la voix telle qu'on l'entend."""
    import io
    import wave
    import numpy as np
    import torch
    from TTS.utils.synthesizer import Synthesizer
    run = latest_run(speaker)
    cands = sorted(run.glob("checkpoint_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
    sentences = SENTENCES[lang_of(speaker)] + CHECK_EXTRA[lang_of(speaker)]
    if wide:
        sentences = wide_sentences(speaker, wide)
    scores = {}
    for ck in [Path(a) for a in also or []] + cands:
        synth = Synthesizer(tts_checkpoint=str(ck), tts_config_path=str(run / "config.json"),
                            use_cuda=torch.cuda.is_available())
        m = synth.tts_model
        if noise is not None:
            m.inference_noise_scale = noise
        if noise_dp is not None:
            m.inference_noise_scale_dp = noise_dp
        errs = []
        for s in sentences:
            torch.manual_seed(0)
            wav = np.asarray(synth.tts(s), dtype=np.float32)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(synth.output_sample_rate)
                w.writeframes((np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes())
            errs.append(_cer(s, _asr(buf.getvalue(), lang_of(speaker), how)))
        scores[ck.name] = sum(errs) / len(errs)
        print(f"{ck.name:22} lettres mal comprises : {scores[ck.name]:.1%}", flush=True)
        del synth
        torch.cuda.empty_cache()
    (run / "check.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    bar = min([MAX_CER] + [scores[Path(a).name] - 1e-9 for a in also or []])
    ok = [c for c in cands if scores[c.name] <= bar]
    if not ok:
        print(f"Aucune sauvegarde sous {bar:.1%} : la voix actuelle reste utilisée.")
        return
    # la plus entraînée parmi celles qui se comprennent (la plus proche du locuteur), ou la mieux comprise
    best = min(ok, key=lambda c: scores[c.name]) if pick == "best" else ok[-1]
    state = torch.load(best, map_location="cpu", weights_only=False)
    torch.save({"model": state["model"], "config": state.get("config"), "step": state.get("step")},
               run / "approved_model.pth")
    print(f"Validée : {best.name} ({scores[best.name]:.0%}) -> {run / 'approved_model.pth'}")


def wide_sentences(speaker: str, n: int) -> list:
    """n phrases variées (25 à 110 lettres), toujours les mêmes : tshiluba = corpus de phrases écrites,
    lingala = phrases du test LRSC."""
    import random
    if lang_of(speaker) == "lua":
        src = ROOT / "dataset" / "sources" / "tshiluba" / "phrases.jsonl"
        rows = [json.loads(l)["text"] for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    elif lang_of(speaker) == "kg":
        src = ROOT / "dataset" / "sources" / "kikongo" / "phrases.jsonl"
        rows = [json.loads(l)["kg"] for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        rows = [json.loads(l)["lingala"] for l in (LRSC / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip() and json.loads(l).get("split") == "test"]
    random.seed(7)
    pool = [clean_text(t) for t in random.sample(rows, min(len(rows), 10 * n))]
    return [t for t in pool if t and 25 <= len(t) <= 110][:n]


def _with_gpu(speaker: str, run) -> None:
    with gpu_for_training(speaker):
        run()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "train", "check", "sample"])
    ap.add_argument("--speaker", default="florent")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="repartir du meilleur modèle du dernier entraînement")
    ap.add_argument("--lr", type=float, default=5e-5, help="taux d'apprentissage (plus bas pour une reprise)")
    ap.add_argument("--no-freeze", action="store_true", help="entraîner aussi le lecteur de texte (lingala : déconseillé)")
    ap.add_argument("--freeze", action="store_true",
                    help="garder le lecteur de texte figé (défaut en lingala ; en tshiluba, garde l'articulation)")
    ap.add_argument("--max-clips", type=int, default=100000, help="prepare : nombre maximum de phrases")
    ap.add_argument("--fp16", action="store_true", help="calcul rapide en demi-précision")
    ap.add_argument("--from", dest="start_from", help="train : repartir de cette sauvegarde (.pth)")
    ap.add_argument("--save-step", type=int, default=500, help="train : une sauvegarde tous les N pas")
    ap.add_argument("--keep", type=int, default=3, help="train : nombre de sauvegardes gardées")
    ap.add_argument("--asr", choices=["auto", "site", "local"], default="auto",
                    help="check : reconnaissance du site (backend lancé) ou chargée localement")
    ap.add_argument("--pick", choices=["latest", "best"], default="latest",
                    help="check : valider la plus entraînée sous le seuil, ou la mieux comprise")
    ap.add_argument("--also", nargs="*", help="check : voix actuelles (.pth) à battre pour être validée")
    ap.add_argument("--wide", type=int, default=0, help="check : nombre de phrases du corpus à faire écouter")
    ap.add_argument("--noise", type=float, help="check : hasard du timbre, comme voice_server")
    ap.add_argument("--noise-dp", type=float, help="check : hasard du rythme, comme voice_server")
    a = ap.parse_args()
    {"prepare": lambda: prepare(a.speaker, a.max_clips),
     "train": lambda: _with_gpu(a.speaker, lambda: train(a.speaker, a.epochs, a.batch, a.resume, a.lr,
                                                             False if a.no_freeze else (True if a.freeze else None), a.fp16,
                                                             a.start_from, a.save_step, a.keep)),
     "check": lambda: check(a.speaker, a.asr, a.pick, a.also, a.wide, a.noise, a.noise_dp),
     "sample": lambda: sample(a.speaker)}[a.step]()
