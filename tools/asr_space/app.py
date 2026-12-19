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
import logging
import os
import threading

import numpy as np
import torch
import io
import wave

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
LN_TEST = "mbote na yo, ozali malamu? nazali kosolola na yo na lingala lelo."

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # GPU sur Kaggle, processeur sur un Space
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
torch.set_num_threads(max(1, os.cpu_count() or 2))
app = FastAPI(title="OkapiAI ASR")
_lock = threading.Lock()
_mms: dict = {}
_lua: dict = {}
_tts: dict = {}
_coqui: dict = {}   # {"synth", "speaker", "rate"} : voix lingala Coqui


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
        if not _coqui and LN_COQUI:
            _load_coqui()
        for voice, repo in TTS_VOICES.items():
            if voice in _tts or (voice == "ln" and _coqui):
                continue
            try:  # ~150 Mo par voix ; en float32 (VITS est instable en float16)
                _tts[voice] = (AutoTokenizer.from_pretrained(repo), VitsModel.from_pretrained(repo).to(DEVICE).eval())
                log.info("Voix %s chargée (%s)", voice, repo)
            except Exception as exc:
                log.warning("Voix %s indisponible : %s", voice, exc)


def _to16k(wav: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return wav.astype(np.float32)
    n = int(len(wav) * SAMPLE_RATE / rate)
    return np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)


def _load_coqui() -> None:
    """Voix lingala Coqui ; choisit le locuteur le mieux compris par la reconnaissance lingala (MMS)."""
    try:
        import difflib
        from huggingface_hub import hf_hub_download
        from TTS.tts.utils.speakers import SpeakerManager
        from TTS.utils.synthesizer import Synthesizer
        files = {k: hf_hub_download(LN_COQUI, f) for k, f in
                 (("ckpt", "model_last.pth"), ("config", "config.json"), ("speakers", "speakers.pth"))}
        synth = Synthesizer(tts_checkpoint=files["ckpt"], tts_config_path=files["config"],
                            tts_speakers_file=files["speakers"], use_cuda=DEVICE == "cuda")
        if synth.tts_model.speaker_manager is None:
            synth.tts_model.speaker_manager = SpeakerManager(speaker_id_file_path=files["speakers"])
        speakers = sorted(synth.tts_model.speaker_manager.speaker_names)
        rate = synth.output_sample_rate
        best = (-1.0, speakers[0])
        for spk in speakers:
            wav = np.asarray(synth.tts(text=LN_TEST, speaker_name=spk, split_sentences=False), dtype=np.float32)
            heard, _ = _mms_run(_to16k(wav, rate), "lin")
            score = difflib.SequenceMatcher(None, LN_TEST.replace(",", "").replace("?", "").replace(".", ""),
                                            heard.lower()).ratio()
            log.info("Voix lingala %s : « %s » (ressemblance %.2f)", spk, heard, score)
            best = max(best, (score, spk))
        _coqui.update(synth=synth, speaker=best[1], rate=rate)
        log.info("Voix lingala Coqui retenue : %s (ressemblance %.2f)", best[1], best[0])
    except Exception as exc:  # coqui-tts absent ou modèle illisible : voix MMS de secours
        log.warning("Voix lingala Coqui indisponible : %s", exc)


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
    return {"langs": langs, "loaded": bool(_mms), "device": DEVICE, "tts": sorted(set(_tts) | ({"ln"} if _coqui else set())),
            "ln_voice": f"{LN_COQUI} / {_coqui['speaker']}" if _coqui else TTS_VOICES["ln"]}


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
    lead, pause = float(body.get("lead", 0.15)), float(body.get("pause", 0.35))
    _load()
    coqui = voice == "ln" and bool(_coqui)
    if not coqui and voice not in _tts:
        raise HTTPException(503, f"Voix {voice} indisponible")
    rate = _coqui["rate"] if coqui else _tts[voice][1].config.sampling_rate
    pieces = []
    with _lock:
        for s in sentences:
            if coqui:
                wav = np.asarray(_coqui["synth"].tts(text=s[:400], speaker_name=_coqui["speaker"],
                                                     split_sentences=False), dtype=np.float32)
            else:
                tok, model = _tts[voice]
                inputs = tok(s[:400], return_tensors="pt").to(DEVICE)
                if inputs["input_ids"].shape[-1] <= 1:
                    continue
                with torch.inference_mode():
                    wav = model(**inputs).waveform[0].float().cpu().numpy()
            if not wav.size:
                continue
            if pieces:
                pieces.append(np.zeros(int(rate * pause), dtype=np.float32))
            pieces.append(wav)
    if not pieces:
        raise HTTPException(400, "Rien de prononçable")
    # court silence au début : sans lui, le navigateur avale la première syllabe
    audio = np.concatenate([np.zeros(int(rate * lead), dtype=np.float32), *pieces,
                            np.zeros(int(rate * 0.08), dtype=np.float32)])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return Response(buf.getvalue(), media_type="audio/wav")
