"""Lectures à voix haute : phrases à lire et contrôle des enregistrements (page /enregistrer.html).

Sert à entraîner la voix et l'écoute d'une langue qui n'a pas d'enregistrements publics : le kikongo.
Les phrases viennent de dataset/sources/kikongo/phrases.jsonl ; chaque personne les reçoit dans son
propre ordre, pour que plusieurs lecteurs couvrent plus de phrases différentes.
"""
import hashlib
import io
import re
import threading

import numpy as np
import soundfile as sf

from ..config import DATASET_DIR
from .lexicon import key
from .parallels import read_jsonl

SOURCES = {"kg": DATASET_DIR / "sources" / "kikongo" / "phrases.jsonl"}
MIN_WORDS, MAX_WORDS = 3, 14        # ni mot isolé, ni phrase qu'on ne peut pas lire d'un souffle
MIN_S, MAX_S = 0.8, 12.0            # 12 s : limite de la carte graphique à l'entraînement de la voix
MIN_RATE = 16000
MIN_PEAK = 0.05                     # en dessous, la voix se confond avec le bruit
CLIP_SHARE = 0.001                  # part d'échantillons au maximum : son saturé

_lock = threading.Lock()
_cache: dict[str, dict[str, dict]] = {}


class BadRecording(ValueError):
    """Enregistrement inutilisable ; le message est montré à la personne."""


def sentences(lang: str) -> dict[str, dict]:
    """{identifiant: {key, text, fr}}. L'identifiant dépend du texte : il survit aux réimports."""
    with _lock:
        if lang not in _cache:
            out, seen = {}, set()
            for r in read_jsonl(SOURCES[lang]) if lang in SOURCES else []:
                text = " ".join(r[lang].split())
                k = key(text)
                if k in seen or not MIN_WORDS <= len(text.split()) <= MAX_WORDS or re.search(r'[\d\[\]()"/]', text):
                    continue
                seen.add(k)
                uid = hashlib.sha1(k.encode()).hexdigest()[:12]
                out[uid] = {"key": uid, "text": text[:1].upper() + text[1:], "fr": r["fr"]}
            _cache[lang] = out
        return _cache[lang]


def next_for(lang: str, user_id: int, done: set[str], n: int = 5) -> list[dict]:
    todo = [s for k, s in sentences(lang).items() if k not in done]
    return sorted(todo, key=lambda s: hashlib.sha1(f"{user_id}:{s['key']}".encode()).digest())[:n]


def check_audio(data: bytes) -> tuple[bytes, float]:
    """(FLAC, durée en secondes) d'un enregistrement FLAC ou WAV correct ; BadRecording sinon.

    Le FLAC est recompressé au maximum, SANS PERTE : mêmes échantillons, environ 3 fois moins de place."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            rate, frames = f.samplerate, f.frames
            if f.format not in ("FLAC", "WAV") or f.subtype != "PCM_16" or f.channels != 1 or rate < MIN_RATE:
                raise BadRecording("Format audio inattendu : FLAC ou WAV 16 bits mono, 16 kHz au moins.")
            if frames > MAX_S * rate:           # avant de décompresser
                raise BadRecording("Enregistrement trop long : 12 secondes au maximum.")
            samples = f.read(int(MAX_S * rate) + 1, dtype="int16")
    except sf.SoundFileError:
        raise BadRecording("Fichier audio illisible.")
    if len(samples) < MIN_S * rate:
        raise BadRecording("Enregistrement trop court : lisez la phrase entière.")
    if len(samples) != frames:
        raise BadRecording("Fichier audio incomplet : réessayez.")
    level = np.abs(samples.astype(np.int32))
    if level.max() / 32768 < MIN_PEAK:
        raise BadRecording("On vous entend à peine : rapprochez-vous du micro.")
    if (level >= 32700).mean() > CLIP_SHARE:
        raise BadRecording("Le son sature : éloignez-vous un peu du micro.")
    out = io.BytesIO()
    sf.write(out, samples, rate, format="FLAC", subtype="PCM_16", compression_level=1.0)
    return out.getvalue(), len(samples) / rate
