"""Serveur de reconnaissance vocale d'OkapiAI, à déployer sur un Space Hugging Face (Docker).

Même logique que backend/app/services/speech.py, mais sur la machine du Space :
  - MMS (facebook/mms-1b-all) avec les adaptateurs lin / swh / fra ;
  - tshiluba : abdouaziiz/tshiluba (Whisper small affiné, balise de langue « fr »).

Synthèse vocale (voix d'OkapiAI) :
  - lingala : multilingual-tts/VITS-OpenBible-Lingala (Coqui TTS, CC BY-SA 4.0, 2 locuteurs ;
    le serveur garde celui que sa propre reconnaissance lingala comprend le mieux).
    La voix MMS khof312/mms-tts-lin ne sert plus que de secours : elle ne produit qu'un murmure.
  - swahili et français : voix Meta MMS-TTS (VITS).

API (protégée par l'en-tête X-Okapi-Token si le secret OKAPI_ASR_TOKEN est défini) :
  GET  /health                       -> {"langs": [...], "loaded": bool, "tts": [...]}
  POST /transcribe?lang=ln           corps : PCM int16 mono 16 kHz (application/octet-stream)
                                     -> {"text": "...", "conf": 0.87}
  POST /tts/ln                       corps JSON {"sentences": [...], "lead": 0.15, "pause": 0.35}
                                     -> WAV mono 16 bits (phrases déjà préparées par OkapiAI)

OkapiAI décode l'audio du navigateur lui-même (ffmpeg) et envoie du PCM brut : le Space
n'a pas besoin de ffmpeg et chaque requête reste légère (32 Ko par seconde de parole).
"""
import io
import json
import logging
import os
import re
import threading
import unicodedata
import wave

import numpy as np
import torch

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from transformers import (AutoProcessor, AutoTokenizer, VitsModel, Wav2Vec2ForCTC,
                          WhisperForConditionalGeneration, WhisperProcessor)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("okapi-asr")

SAMPLE_RATE = 16000
MAX_SECONDS = 30
MMS_MODEL = os.getenv("OKAPI_ASR_MODEL", "facebook/mms-1b-all")
LUA_MODEL = os.getenv("OKAPI_ASR_LUA_MODEL", "abdouaziiz/tshiluba")
MMS_LANGS = {"ln": "lin", "sw": "swh", "fr": "fra"}
TOKEN = os.getenv("OKAPI_ASR_TOKEN", "")
# Mêmes voix que backend/app/services/tts.py (licence CC BY-NC 4.0)
TTS_VOICES = {"ln": "khof312/mms-tts-lin", "sw": "facebook/mms-tts-swh", "fr": "facebook/mms-tts-fra"}
MAX_SENTENCES = 40
LN_COQUI = os.getenv("OKAPI_TTS_LN_COQUI", "multilingual-tts/VITS-OpenBible-Lingala")
LN_SPEAKER = os.getenv("OKAPI_TTS_LN_SPEAKER", "").strip()
# Réglages appris par le modèle (config.json d'OpenBible) : débit 1.0, bruit 0.667, rythme 1.0.
# Les baisser aplatit le rythme et l'intonation (accent moins lingala, phrases hachées) :
# on garde donc ceux du modèle par défaut. Une requête peut les changer pour comparer à l'oreille.
LN_LENGTH = float(os.getenv("OKAPI_TTS_LN_LENGTH", "1.0"))
LN_NOISE = float(os.getenv("OKAPI_TTS_LN_NOISE", "0.667"))
LN_NOISE_DP = float(os.getenv("OKAPI_TTS_LN_NOISE_DP", "1.0"))
_LN_LIMITS = {"length": (0.7, 1.4), "noise": (0.0, 1.2), "noise_dp": (0.0, 1.5)}
MMS_SPEAKING_RATE = float(os.getenv("OKAPI_TTS_MMS_RATE", "1.12"))
MMS_NOISE = float(os.getenv("OKAPI_TTS_MMS_NOISE", "0.55"))
MMS_NOISE_DP = float(os.getenv("OKAPI_TTS_MMS_NOISE_DP", "0.55"))
LN_TEST = "mbote na yo, ozali malamu? nazali kosolola na yo na lingala lelo."

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # GPU sur Kaggle, processeur sur un Space
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
torch.set_num_threads(max(1, os.cpu_count() or 2))
app = FastAPI(title="OkapiAI ASR")
_lock = threading.Lock()
_mms: dict = {}
_lua: dict = {}
_tts: dict = {}
_coqui: dict = {}   # {"synth", "speaker", "speakers", "rate"} : voix lingala Coqui
_ready = False      # vrai une fois ASR + TTS complètement chargés
_coqui_error = ""   # raison de l'échec de la voix Coqui (affichée par /health)

_LN_NUM = {
    "units": ["", "moko", "mibale", "misato", "minei", "mitano", "motoba", "nsambo", "mwambe", "libwa"],
    "ten": "zomi", "tens": "ntuku", "hundred": "nkama", "thousand": "nkoto", "and": "na", "zero": "zero",
}


def _say_ln_number(n: int) -> str:
    if n == 0:
        return _LN_NUM["zero"]
    parts = []
    for size, name in ((1000, _LN_NUM["thousand"]), (100, _LN_NUM["hundred"])):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{name} {_say_ln_number(q)}" if q > 1 else name)
    q, n = divmod(n, 10)
    if q:
        parts.append(_LN_NUM["ten"] if q == 1 else f"{_LN_NUM['tens']} {_LN_NUM['units'][q]}")
    if n:
        parts.append(_LN_NUM["units"][n])
    return f" {_LN_NUM['and']} ".join(parts)


def _prepare_coqui_ln(text: str) -> str:
    """Prépare le texte pour VITS-OpenBible-Lingala : minuscules a-z, nombres en lingala,
    x->ks, q->k, tout en GARDANT la ponctuation (. , ? !) pour une intonation naturelle."""
    t = (text.replace("ɛ", "e").replace("Ɛ", "e").replace("ε", "e").replace("Ε", "e")
         .replace("ɔ", "o").replace("Ɔ", "o").replace("’", "'").replace("…", "."))
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    t = t.lower()
    # « 3 000 », « 3.000 », « 3,000 » : un seul nombre (les groupes de 3 chiffres sont recollés)
    t = re.sub(r"(?<=\d)[ \u00a0\u202f.,](?=\d{3}(?!\d))", "", t)
    # jusqu'à 999 999 : en lingala ; au-delà (téléphone, code…) : chiffre par chiffre
    t = re.sub(r"\d+", lambda m: f" {_say_ln_number(int(m.group(0)))} " if len(m.group(0)) <= 6
               else " " + " ".join(_say_ln_number(int(d)) for d in m.group(0)) + " ", t)
    t = t.replace("x", "ks").replace("q", "k")
    t = re.sub(r"[^a-z' ,.?!-]", " ", t)
    t = re.sub(r"\s+([,.?!])", r"\1", " ".join(t.split())).strip()
    if t and not re.search(r"[.?!]$", t):
        t += "."
    return t


def _prepare_mms(text: str, voice: str) -> str:
    """Nettoie une phrase pour MMS-TTS (retire la ponctuation finale non vocalisée par MMS)."""
    t = text.strip(" .,!?;:…")
    return t if voice == "fr" else t.lower()


def _trim_silence(wav: np.ndarray, rate: int, thresh_db: float = -40.0, pad_ms: int = 35) -> np.ndarray:
    """Rogne les longs silences internes générés par VITS en début/fin de phrase (évite l'effet haché)."""
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return wav
    thresh = peak * (10.0 ** (thresh_db / 20.0))
    idx = np.flatnonzero(np.abs(wav) > thresh)
    if idx.size == 0:
        return wav
    pad = int(rate * pad_ms / 1000.0)
    a = max(0, int(idx[0]) - pad)
    b = min(wav.size, int(idx[-1]) + pad)
    out = wav[a:b].copy()
    fade = min(int(rate * 0.008), out.size // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def _normalize_audio(wav: np.ndarray, target_rms: float = 0.11, max_peak: float = 0.88, max_gain: float = 6.0) -> np.ndarray:
    """Normalise doucement le volume sonore (évite le murmure MMS et les écarts entre phrases)."""
    if wav.size == 0:
        return wav
    rms = float(np.sqrt(np.mean(wav * wav)))
    peak = float(np.max(np.abs(wav)))
    if rms < 1e-4 or peak < 1e-4:
        return wav
    gain = min(target_rms / rms, max_peak / peak, max_gain)
    return (wav * gain).astype(np.float32)


def _load() -> None:
    """Charge les modèles une seule fois (au démarrage, en arrière-plan)."""
    global _ready
    with _lock:
        if not _mms:
            proc = AutoProcessor.from_pretrained(MMS_MODEL, target_lang="lin")
            model = Wav2Vec2ForCTC.from_pretrained(MMS_MODEL, target_lang="lin", ignore_mismatched_sizes=True)
            _mms.update(proc=proc, model=model.to(DEVICE, DTYPE).eval(), adapter="lin")
            log.info("MMS chargé (%s) sur %s", MMS_MODEL, DEVICE)
        if not _lua and LUA_MODEL:
            try:
                _lua.update(proc=WhisperProcessor.from_pretrained(LUA_MODEL),
                            model=WhisperForConditionalGeneration.from_pretrained(LUA_MODEL, torch_dtype=DTYPE).to(DEVICE).eval())
                log.info("Tshiluba chargé (%s)", LUA_MODEL)
            except Exception as exc:  # le reste du service fonctionne sans le tshiluba
                log.warning("Tshiluba indisponible : %s", exc)
        if not _coqui and LN_COQUI:
            _load_coqui()
        for voice, repo in TTS_VOICES.items():
            if voice in _tts or (voice == "ln" and _coqui):
                continue
            try:  # ~150 Mo par voix ; en float32 (VITS est instable en float16)
                tok = AutoTokenizer.from_pretrained(repo)
                m = VitsModel.from_pretrained(repo).to(DEVICE).eval()
                m.config.speaking_rate = MMS_SPEAKING_RATE
                m.config.noise_scale = MMS_NOISE
                m.config.noise_scale_duration = MMS_NOISE_DP
                _tts[voice] = (tok, m)
                log.info("Voix %s chargée (%s, rate=%.2f)", voice, repo, MMS_SPEAKING_RATE)
            except Exception as exc:
                log.warning("Voix %s indisponible : %s", voice, exc)
        _ready = True


def _to16k(wav: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return wav.astype(np.float32)
    n = int(len(wav) * SAMPLE_RATE / rate)
    return np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)


def _load_coqui() -> None:
    """Voix lingala Coqui ; règle vitesse/prosodie puis choisit le locuteur (ou OKAPI_TTS_LN_SPEAKER)."""
    try:
        import difflib
        from huggingface_hub import hf_hub_download
        from TTS.tts.utils.speakers import SpeakerManager
        from TTS.utils.synthesizer import Synthesizer
        from pathlib import Path
        local_dir = Path(LN_COQUI)
        if local_dir.is_dir():
            ckpt = next((local_dir / f for f in ("approved_model.pth", "model_last.pth", "best_model.pth")
                         if (local_dir / f).is_file()), None)
            cfg_file = local_dir / "config.json"
            if ckpt is None or not cfg_file.is_file():
                raise FileNotFoundError(f"Modèle Coqui incomplet dans {local_dir}")
            files = {"ckpt": str(ckpt), "config": str(cfg_file)}
            spk_file = local_dir / "speakers.pth"
            if spk_file.is_file():
                files["speakers"] = str(spk_file)
        else:
            ckpt = None
            for fname in ("model_last.pth", "approved_model.pth"):
                try:
                    ckpt = hf_hub_download(LN_COQUI, fname)
                    break
                except Exception:
                    continue
            if ckpt is None:
                ckpt = hf_hub_download(LN_COQUI, "model_last.pth")
            files = {"ckpt": ckpt, "config": hf_hub_download(LN_COQUI, "config.json")}
        with open(files["config"], encoding="utf-8") as fh:
            cfg = json.load(fh)
        args = cfg.get("model_args") or {}
        # OpenBible déclare 2 locuteurs (speakers.pth), mais le modèle a été entraîné SANS plongement de
        # locuteur (use_speaker_embedding=false) : c'est en fait une voix unique. Lui passer speakers.pth
        # le fait passer pour multi-locuteur et Coqui exige alors un nom qu'il ne sait pas utiliser.
        multi = bool(args.get("use_speaker_embedding") or cfg.get("use_speaker_embedding"))
        if multi and "speakers" not in files:
            files["speakers"] = hf_hub_download(LN_COQUI, "speakers.pth")
        if not multi:
            files.pop("speakers", None)
        synth = Synthesizer(tts_checkpoint=files["ckpt"], tts_config_path=files["config"],
                            tts_speakers_file=files.get("speakers"), use_cuda=DEVICE == "cuda")
        if multi and synth.tts_model.speaker_manager is None:
            synth.tts_model.speaker_manager = SpeakerManager(speaker_id_file_path=files["speakers"])
        if not multi:
            synth.tts_model.speaker_manager = None
        # Coqui coupe le son au premier silence trouvé (do_trim_silence, actif par défaut) : la pause
        # après « ! », « . » ou une virgule supprimait toute la fin de la phrase. Nous rognons nous-mêmes.
        try:
            synth.tts_config.audio["do_trim_silence"] = False
        except Exception:
            synth.tts_config.audio.do_trim_silence = False
        # Réglage vitesse & prosodie avant l'évaluation des locuteurs
        m = synth.tts_model
        m.length_scale = LN_LENGTH
        m.inference_noise_scale = LN_NOISE
        m.inference_noise_scale_dp = LN_NOISE_DP
        speakers = sorted(synth.tts_model.speaker_manager.speaker_names) if multi else ["unique"]
        rate = synth.output_sample_rate
        if LN_SPEAKER and LN_SPEAKER in speakers:
            chosen = LN_SPEAKER
            log.info("Voix lingala Coqui forcée : %s (len=%.2f, noise=%.2f, dp=%.2f)",
                     chosen, LN_LENGTH, LN_NOISE, LN_NOISE_DP)
        else:
            best = (-1.0, speakers[0])
            for spk in speakers:
                wav = np.asarray(synth.tts(text=LN_TEST, speaker_name=spk if multi else None,
                                           split_sentences=False), dtype=np.float32)
                dur = len(wav) / float(rate)
                heard, _ = _mms_run(_to16k(wav, rate), "lin")
                score = difflib.SequenceMatcher(None, LN_TEST.replace(",", "").replace("?", "").replace(".", ""),
                                                heard.lower()).ratio()
                log.info("Voix lingala %s (%.2fs) : « %s » (ressemblance %.2f)", spk, dur, heard, score)
                best = max(best, (score, spk))
            chosen = best[1]
            log.info("Voix lingala Coqui retenue : %s (ressemblance %.2f, len=%.2f, noise=%.2f, dp=%.2f)",
                     chosen, best[0], LN_LENGTH, LN_NOISE, LN_NOISE_DP)
        _coqui.update(synth=synth, speaker=chosen, speakers=speakers, rate=rate, multi=multi)
    except Exception as exc:  # coqui-tts absent ou modèle illisible : voix MMS de secours
        global _coqui_error
        import traceback
        _coqui_error = f"{type(exc).__name__}: {exc}"[:600]
        log.warning("Voix lingala Coqui indisponible : %s\n%s", exc, traceback.format_exc())


@app.on_event("startup")
def _warmup() -> None:
    threading.Thread(target=_load, daemon=True).start()


def _check(token: str | None) -> None:
    if TOKEN and token != TOKEN:
        raise HTTPException(401, "Jeton invalide")


def _mms_run(audio: np.ndarray, code: str) -> tuple[str, float]:
    proc, model = _mms["proc"], _mms["model"]
    if _mms["adapter"] != code:
        proc.tokenizer.set_target_lang(code)
        model.load_adapter(code)
        _mms["adapter"] = code
    values = proc(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(DEVICE, DTYPE)
    with torch.inference_mode():
        probs = model(values).logits[0].float().softmax(-1)
    ids = probs.argmax(-1)
    speech = ids != proc.tokenizer.pad_token_id
    conf = float(probs.max(-1).values[speech].mean()) if speech.any() else 0.0
    return proc.decode(ids).strip(), conf


def _lua_run(audio: np.ndarray) -> tuple[str, float]:
    proc, model = _lua["proc"], _lua["model"]
    feats = proc(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = model.generate(feats.to(DEVICE, DTYPE), language="fr", task="transcribe", max_new_tokens=200)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip(), 1.0


@app.get("/health")
def health(x_okapi_token: str | None = Header(None)):
    _check(x_okapi_token)
    langs = list(MMS_LANGS) + (["lua"] if _lua or LUA_MODEL else [])
    ln_voice = (
        f"{LN_COQUI} / {_coqui['speaker']} (len={LN_LENGTH:.2f},n={LN_NOISE:.2f},dp={LN_NOISE_DP:.2f})"
        if _coqui else f"{TTS_VOICES['ln']} (rate={MMS_SPEAKING_RATE:.2f})"
    )
    return {
        "langs": langs,
        "loaded": _ready,
        "device": DEVICE,
        "tts": sorted(set(_tts) | ({"ln"} if _coqui else set())),
        "ln_voice": ln_voice,
        **({"ln_speakers": _coqui["speakers"]} if _coqui else {}),
        **({"ln_error": _coqui_error} if _coqui_error and not _coqui else {}),
    }


@app.post("/transcribe")
async def transcribe(request: Request, lang: str, x_okapi_token: str | None = Header(None)):
    _check(x_okapi_token)
    if lang not in MMS_LANGS and lang != "lua":
        raise HTTPException(400, f"Langue non prise en charge : {lang}")
    raw = await request.body()
    if not raw or len(raw) % 2:
        raise HTTPException(400, "Audio attendu : PCM int16 mono 16 kHz")
    audio = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0)[: MAX_SECONDS * SAMPLE_RATE]
    _load()  # bloque seulement si une requête arrive avant la fin du chargement
    with _lock:
        if lang == "lua":
            if not _lua:
                raise HTTPException(503, "Modèle tshiluba indisponible")
            text, conf = _lua_run(audio)
        else:
            text, conf = _mms_run(audio, MMS_LANGS[lang])
    return {"text": text, "conf": round(conf, 4)}


@app.post("/tts/{voice}")
async def tts(voice: str, request: Request, x_okapi_token: str | None = Header(None)):
    """Phrases (déjà préparées par OkapiAI : sans tons, coupées) -> un WAV, avec les silences."""
    _check(x_okapi_token)
    if voice not in TTS_VOICES:
        raise HTTPException(400, f"Voix inconnue : {voice}")
    body = await request.json()
    sentences = [s for s in body.get("sentences", []) if isinstance(s, str) and s.strip()][:MAX_SENTENCES]
    if not sentences:
        raise HTTPException(400, "Aucune phrase à dire")
    lead, pause = float(body.get("lead", 0.08)), float(body.get("pause", 0.3))
    # réglages ponctuels de la voix lingala (comparaison à l'oreille), bornés
    tune = {}
    for key, (lo, hi) in _LN_LIMITS.items():
        if isinstance(body.get(key), (int, float)):
            tune[key] = min(hi, max(lo, float(body[key])))
    _load()
    coqui = voice == "ln" and bool(_coqui)
    if not coqui and voice not in _tts:
        raise HTTPException(503, f"Voix {voice} indisponible")
    rate = _coqui["rate"] if coqui else _tts[voice][1].config.sampling_rate
    pieces = []
    with _lock:
      m = _coqui["synth"].tts_model if coqui else None
      saved = (m.length_scale, m.inference_noise_scale, m.inference_noise_scale_dp) if m is not None else None
      try:
        if m is not None:
            m.length_scale = tune.get("length", saved[0])
            m.inference_noise_scale = tune.get("noise", saved[1])
            m.inference_noise_scale_dp = tune.get("noise_dp", saved[2])
        for s in sentences:
            if coqui:
                cleaned = _prepare_coqui_ln(s[:400])
                if not cleaned or not re.search(r"[a-z]", cleaned):
                    continue
                # une phrase à la fois (« Mbote! Ozali malamu? » = 2 phrases) : intonation propre à chacune
                parts = [p for p in re.split(r"(?<=[.?!])\s+", cleaned) if re.search(r"[a-z]", p)]
                spk = _coqui["speaker"] if _coqui["multi"] else None
                gap = np.zeros(int(rate * pause), dtype=np.float32)
                chunks = []
                for part in parts:
                    one = np.asarray(_coqui["synth"].tts(text=part, speaker_name=spk, split_sentences=False), dtype=np.float32)
                    one = _trim_silence(one, rate, -55.0, 120)
                    if one.size:
                        chunks += ([gap] if chunks else []) + [one]
                if not chunks:
                    continue
                wav = np.concatenate(chunks)
            else:
                cleaned = _prepare_mms(s[:400], voice)
                if not cleaned:
                    continue
                tok, model = _tts[voice]
                inputs = tok(cleaned, return_tensors="pt").to(DEVICE)
                if inputs["input_ids"].shape[-1] <= 1:
                    continue
                with torch.inference_mode():
                    wav = model(**inputs).waveform[0].float().cpu().numpy()
            # Coqui : rognage doux (les voyelles finales du lingala sont faibles, un seuil serré les coupe)
            wav = _trim_silence(wav, rate, -55.0, 120) if coqui else _trim_silence(wav, rate)
            if not wav.size:
                continue
            if pieces:
                pieces.append(np.zeros(int(rate * pause), dtype=np.float32))
            pieces.append(wav)
      finally:
        if saved is not None:
            m.length_scale, m.inference_noise_scale, m.inference_noise_scale_dp = saved
    if not pieces:
        raise HTTPException(400, "Rien de prononçable")
    spoken = _normalize_audio(np.concatenate(pieces))
    # court silence au début : sans lui, le navigateur avale la première syllabe
    audio = np.concatenate([np.zeros(int(rate * lead), dtype=np.float32), spoken,
                            np.zeros(int(rate * 0.05), dtype=np.float32)])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return Response(buf.getvalue(), media_type="audio/wav")
