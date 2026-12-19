"""Lectures à voix haute : phrases à lire et contrôle des enregistrements (page /enregistrer.html).

Sert à entraîner la voix et l'écoute d'une langue qui n'a pas d'enregistrements publics : le kikongo.
Les phrases viennent de dataset/sources/kikongo/phrases.jsonl ; chaque personne les reçoit dans son
propre ordre, pour que plusieurs lecteurs couvrent plus de phrases différentes.
"""
import hashlib
import io
import re
import sys
import threading
import wave
from array import array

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


def check_wav(data: bytes) -> float:
    """Durée en secondes d'un WAV 16 bits mono correct ; BadRecording sinon."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() < MIN_RATE:
                raise BadRecording("Format audio inattendu : WAV 16 bits mono, 16 kHz au moins.")
            rate, raw = w.getframerate(), w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        raise BadRecording("Fichier audio illisible.")
    samples = array("h")
    samples.frombytes(raw[:len(raw) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    seconds = len(samples) / rate
    if seconds < MIN_S:
        raise BadRecording("Enregistrement trop court : lisez la phrase entière.")
    if seconds > MAX_S:
        raise BadRecording("Enregistrement trop long : 12 secondes au maximum.")
    if max(max(samples), -min(samples)) / 32768 < MIN_PEAK:
        raise BadRecording("On vous entend à peine : rapprochez-vous du micro.")
    if sum(1 for s in samples if abs(s) >= 32700) > CLIP_SHARE * len(samples):
        raise BadRecording("Le son sature : éloignez-vous un peu du micro.")
    return seconds
