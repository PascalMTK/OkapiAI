"""Serveur de reconnaissance vocale d'OkapiAI, à déployer sur un Space Hugging Face (Docker).

Même logique que backend/app/services/speech.py, mais sur la machine du Space :
  - MMS (facebook/mms-1b-all) avec les adaptateurs lin / swh / fra ;
  - tshiluba : abdouaziiz/tshiluba (Whisper small affiné, balise de langue « fr »).

API (protégée par l'en-tête X-Okapi-Token si le secret OKAPI_ASR_TOKEN est défini) :
  GET  /health                       -> {"langs": [...], "loaded": bool}
  POST /transcribe?lang=ln           corps : PCM int16 mono 16 kHz (application/octet-stream)
                                     -> {"text": "...", "conf": 0.87}

OkapiAI décode l'audio du navigateur lui-même (ffmpeg) et envoie du PCM brut : le Space
n'a pas besoin de ffmpeg et chaque requête reste légère (32 Ko par seconde de parole).
"""
import logging
import os
import threading

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException, Request
from transformers import (AutoProcessor, Wav2Vec2ForCTC, WhisperForConditionalGeneration,
                          WhisperProcessor)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("okapi-asr")

SAMPLE_RATE = 16000
MAX_SECONDS = 30
MMS_MODEL = os.getenv("OKAPI_ASR_MODEL", "facebook/mms-1b-all")
LUA_MODEL = os.getenv("OKAPI_ASR_LUA_MODEL", "abdouaziiz/tshiluba")
MMS_LANGS = {"ln": "lin", "sw": "swh", "fr": "fra"}
TOKEN = os.getenv("OKAPI_ASR_TOKEN", "")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # GPU sur Kaggle, processeur sur un Space
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
torch.set_num_threads(max(1, os.cpu_count() or 2))
app = FastAPI(title="OkapiAI ASR")
_lock = threading.Lock()
_mms: dict = {}
_lua: dict = {}


def _load() -> None:
    """Charge les modèles une seule fois (au démarrage, en arrière-plan)."""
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
    return {"langs": langs, "loaded": bool(_mms), "device": DEVICE}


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
