"""Reconnaissance vocale (voix -> texte).

Moteur principal : Meta MMS (facebook/mms-1b-all, wav2vec2 + adaptateurs par langue),
qui reconnaît le lingala, le swahili et le français. Le kikongo n'a pas de modèle public :
l'adaptateur lingala le transcrit, puis son vocabulaire corrige (voir MMS_LANGS).

Tshiluba : MMS ne le couvre pas ; on utilise abdouaziiz/tshiluba (Whisper small affiné sur
7 800 phrases tshiluba, 15 % de mots faux, Apache-2.0), copié dans backend/models/whisper-tshiluba.

Repli : faster-whisper (OKAPI_ASR=whisper), qui ne couvre que fr / sw / ln.

Le modèle n'est utilisé que s'il est déjà téléchargé (sinon la 1re requête bloquerait
le temps de télécharger ~4 Go). Pour le télécharger : voir le README, ou
OKAPI_ASR_AUTO_DOWNLOAD=1.
"""
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Optional

log = logging.getLogger("okapiai.speech")

ASR_ENGINE = os.getenv("OKAPI_ASR", "mms")             # mms | whisper | off
# Copie locale (backend/models/mms-1b-all, ex. sur un autre disque) si elle existe, sinon le cache Hugging Face
_LOCAL_MMS = Path(__file__).resolve().parents[2] / "models" / "mms-1b-all"
MMS_MODEL = os.getenv("OKAPI_ASR_MODEL") or (str(_LOCAL_MMS) if (_LOCAL_MMS / "model.safetensors").exists()
                                            else "facebook/mms-1b-all")
AUTO_DOWNLOAD = os.getenv("OKAPI_ASR_AUTO_DOWNLOAD") == "1"
# auto = carte graphique si disponible ; cpu = processeur (utile quand la carte est occupée, ~4 s/phrase)
ASR_DEVICE = os.getenv("OKAPI_ASR_DEVICE", "auto")
from .gpu import preferred_device  # noqa: E402
SURE = 0.92  # détection automatique : au-delà de cette confiance, inutile d'essayer l'autre langue
# La 1re langue (le lingala) l'emporte à confiance presque égale : sur une phrase courte comme
# « mbote », le swahili gagnait d'un cheveu (0,674 contre 0,672) avec une transcription absurde.
PREFER = 0.05
LEXICON_BONUS = 0.10   # la transcription lingala est faite de mots lingala connus


def _known_lingala(lang: str, text: str) -> bool:
    """La plupart des mots transcrits (en lingala) figurent dans le dictionnaire lingala."""
    if lang != "ln" or not text:
        return False
    try:
        from .lexicon import key, lexicon
        words = [w for w in key(text).split() if len(w) > 1]
        known = sum(1 for w in words if lexicon.lookup(w, fuzzy=False)[1])
        return bool(words) and known / len(words) >= 0.5
    except Exception:
        return False
_LN_ADAPTER = _LOCAL_MMS.parent / "mms-lin-affine" / "adapter.lin.safetensors"
# Kikongo : MMS n'a pas de modèle pour lui. L'adaptateur lingala écrit les mêmes sons bantous,
# dans sa version d'origine : celle affinée sur le lingala « lingalise » (beto ta monana -> totamona).
# Le vocabulaire kikongo corrige ensuite la transcription (hearing.py).
MMS_LANGS = {"ln": "lin", "sw": "swh", "fr": "fra", "kg": "lin-origine"}
WHISPER_LANGS = {"fr": "fr", "sw": "sw", "ln": "ln"}
WHISPER_SIZE = os.getenv("OKAPI_WHISPER_MODEL", "small")
SAMPLE_RATE = 16000


def load_audio(path: Path):
    """N'importe quel format navigateur (webm/ogg/m4a/wav) -> float32 mono 16 kHz (numpy)."""
    import numpy as np
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = "ffmpeg"
    out = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path), "-f", "f32le",
                          "-ac", "1", "-ar", str(SAMPLE_RATE), "-"], capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32)


class MMSRecognizer:
    def __init__(self):
        self._lock = threading.Lock()
        self._model = self._proc = self._device = None
        self._adapter = None
        self._failed = False

    def available(self) -> bool:
        if self._failed:
            return False
        if self._model is not None:
            return True
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        if AUTO_DOWNLOAD:
            return True
        needed = ("model.safetensors", "adapter.lin.safetensors")
        if Path(MMS_MODEL).is_dir():
            return all((Path(MMS_MODEL) / f).is_file() for f in needed)
        from huggingface_hub import try_to_load_from_cache
        return all(isinstance(try_to_load_from_cache(MMS_MODEL, f), str) for f in needed)

    def _load(self):
        if self._model is not None or self._failed:
            return
        try:
            import torch
            from transformers import AutoProcessor, Wav2Vec2ForCTC
            self._device = preferred_device(ASR_DEVICE)   # cpu pendant un entraînement des voix
            if self._device == "cpu":
                torch.set_num_threads(max(2, (os.cpu_count() or 4) - 2))
            self._proc = AutoProcessor.from_pretrained(MMS_MODEL, target_lang="lin")
            model = Wav2Vec2ForCTC.from_pretrained(MMS_MODEL, target_lang="lin", ignore_mismatched_sizes=True)
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._model = model.to(self._device, dtype).eval()
            self._adapter = None   # _use("lin") chargera aussi l'adaptateur affiné s'il existe
            log.info("MMS chargé (%s) sur %s", MMS_MODEL, self._device)
        except Exception as exc:
            log.warning("Reconnaissance vocale MMS indisponible : %s", exc)
            self._failed = True

    def move(self, device: str) -> None:
        """Passe sur `device` (cpu pendant un entraînement des voix, cuda ensuite)."""
        import torch
        if ASR_DEVICE in ("cpu", "cuda"):
            return  # choix imposé par OKAPI_ASR_DEVICE
        with self._lock:
            if self._model is None or self._device == device:
                return
            self._model = self._model.to(device, torch.float16 if device == "cuda" else torch.float32)
            self._device = device
            log.info("%s déplacé sur %s", type(self).__name__, device)

    def _use(self, code: str):
        fine, code = code == "lin", code.removesuffix("-origine")
        if self._adapter != (code, fine):
            self._proc.tokenizer.set_target_lang(code)
            self._model.load_adapter(code)
            if fine and _LN_ADAPTER.is_file() and os.getenv("OKAPI_ASR_LN_ADAPTER", "on") != "off":
                # adaptateur lingala affiné sur LRSC (tools/train_asr.py train)
                from safetensors.torch import load_file
                state = load_file(str(_LN_ADAPTER))
                self._model.load_state_dict({k: v.to(self._device, self._model.dtype) for k, v in state.items()},
                                            strict=False)
            self._adapter = (code, fine)

    def _run(self, audio, code: str) -> tuple[str, float]:
        """(texte, confiance moyenne) pour un adaptateur de langue."""
        import torch
        self._use(code)
        inputs = self._proc(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        values = inputs.input_values.to(self._device, self._model.dtype)
        with torch.inference_mode():
            logits = self._model(values).logits[0].float()
        probs = logits.softmax(-1)
        ids = probs.argmax(-1)
        blank = self._proc.tokenizer.pad_token_id
        speech = ids != blank
        conf = float(probs.max(-1).values[speech].mean()) if speech.any() else 0.0
        return self._proc.decode(ids).strip(), conf

    def transcribe(self, audio, lang: str) -> Optional[str]:
        with self._lock:
            self._load()
            if self._model is None:
                return None
            return self._run(audio, MMS_LANGS[lang])[0] or None

    def transcribe_code(self, audio, code: str) -> tuple[str, float]:
        """(texte, confiance) avec n'importe quel adaptateur MMS : outils du dataset (tools/import_audio_local.py)."""
        with self._lock:
            self._load()
            return self._run(audio, code) if self._model is not None else ("", 0.0)

    def detect(self, audio, langs: list[str]) -> tuple[Optional[str], Optional[str]]:
        """Essaie chaque langue et garde la transcription la plus sûre (même modèle, sans LID)."""
        with self._lock:
            self._load()
            if self._model is None:
                return None, None
            results = []
            for lang in langs:
                text, conf = self._run(audio, MMS_LANGS[lang])
                known = _known_lingala(lang, text)
                score = conf + (PREFER if lang == langs[0] else 0.0) + (LEXICON_BONUS if known else 0.0)
                log.info("Détection : %s -> %.3f (score %.3f) « %s »", lang, conf, score, text[:60])
                if text:
                    results.append((score, lang, text))
                if conf >= SURE or (known and conf >= 0.6):
                    break  # langue reconnue avec assurance : on gagne le temps du 2e essai
            if not results:
                return None, None
            _, lang, text = max(results)
            return lang, text


class WhisperRecognizer:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self._failed = False

    def available(self) -> bool:
        if self._failed:
            return False
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def transcribe(self, path: Path, lang: str) -> Optional[str]:
        # On décode nous-mêmes avec ffmpeg : le lecteur intégré de faster-whisper (PyAV) peut être
        # incompatible avec la version installée (« unexpected keyword argument 'metadata_errors' »).
        return self.transcribe_array(load_audio(path), lang)

    def transcribe_array(self, audio, lang: str) -> Optional[str]:
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                    self._model = WhisperModel(WHISPER_SIZE, device="auto", compute_type="int8")
                except Exception as exc:
                    log.warning("Whisper indisponible : %s", exc)
                    self._failed = True
                    return None
            segments, _ = self._model.transcribe(audio, language=WHISPER_LANGS[lang],
                                                 vad_filter=True, beam_size=5)
            return " ".join(s.text.strip() for s in segments).strip() or None


_LUA_MODEL = Path(os.getenv("OKAPI_ASR_LUA_MODEL") or Path(__file__).resolve().parents[2] / "models" / "whisper-tshiluba")


class TshilubaRecognizer:
    """Whisper affiné sur le tshiluba (entraîné avec la balise de langue « fr »)."""
    def __init__(self):
        self._lock = threading.Lock()
        self._model = self._proc = self._device = None
        self._failed = False

    def available(self) -> bool:
        if self._failed:
            return False
        try:
            import transformers  # noqa: F401
        except ImportError:
            return False
        return (_LUA_MODEL / "model.safetensors").is_file()

    def _load(self):
        if self._model is not None or self._failed:
            return
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            self._device = preferred_device(ASR_DEVICE)   # cpu pendant un entraînement des voix
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._proc = WhisperProcessor.from_pretrained(_LUA_MODEL)
            self._model = WhisperForConditionalGeneration.from_pretrained(_LUA_MODEL, torch_dtype=dtype).to(self._device).eval()
            log.info("Reconnaissance tshiluba chargée sur %s", self._device)
        except Exception as exc:
            log.warning("Reconnaissance tshiluba indisponible : %s", exc)
            self._failed = True

    def move(self, device: str) -> None:
        """Passe sur `device` (cpu pendant un entraînement des voix, cuda ensuite)."""
        import torch
        if ASR_DEVICE in ("cpu", "cuda"):
            return  # choix imposé par OKAPI_ASR_DEVICE
        with self._lock:
            if self._model is None or self._device == device:
                return
            self._model = self._model.to(device, torch.float16 if device == "cuda" else torch.float32)
            self._device = device
            log.info("%s déplacé sur %s", type(self).__name__, device)

    def transcribe_array(self, audio) -> Optional[str]:
        import torch
        with self._lock:
            self._load()
            if self._model is None:
                return None
            feats = self._proc(audio[: 30 * SAMPLE_RATE], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            with torch.inference_mode():
                ids = self._model.generate(feats.to(self._device, self._model.dtype), language="fr",
                                           task="transcribe", max_new_tokens=200)
            return self._proc.batch_decode(ids, skip_special_tokens=True)[0].strip() or None

    def transcribe(self, path: Path, lang: str) -> Optional[str]:
        return self.transcribe_array(load_audio(path))


class SpeechRecognizer:
    def __init__(self):
        self.mms = MMSRecognizer()
        self.whisper = WhisperRecognizer()
        self.lua = TshilubaRecognizer()

    def _engine(self, lang: str):
        if lang == "lua":
            return self.lua if self.lua.available() else None
        if ASR_ENGINE in ("mms", "auto") and lang in MMS_LANGS and self.mms.available():
            return self.mms
        if ASR_ENGINE in ("whisper", "mms", "auto") and lang in WHISPER_LANGS and self.whisper.available():
            return self.whisper
        return None

    def supports(self, lang: str) -> bool:
        return ASR_ENGINE != "off" and self._engine(lang) is not None

    def transcribe(self, path: Path, lang: str) -> Optional[str]:
        engine = self._engine(lang) if ASR_ENGINE != "off" else None
        if engine is None:
            return None
        try:
            if engine is self.mms:
                return self.mms.transcribe(load_audio(path), lang)
            return engine.transcribe(path, lang)
        except Exception as exc:  # fichier illisible, ffmpeg absent…
            log.warning("Transcription impossible (%s) : %s", lang, exc)
            return None

    def warmup(self) -> None:
        """Charge les modèles à l'avance (appelé au démarrage, en arrière-plan)."""
        if ASR_ENGINE != "off" and self.lua.available():
            with self.lua._lock:
                self.lua._load()
        if ASR_ENGINE != "off" and self.mms.available():
            with self.mms._lock:
                self.mms._load()
        elif ASR_ENGINE != "off" and self.whisper.available():
            import numpy as np
            try:  # charge Whisper et fait un 1er passage à vide (sinon 20 s au 1er message)
                self.whisper.transcribe_array(np.zeros(SAMPLE_RATE, dtype=np.float32), "ln")
            except Exception as exc:
                log.warning("Préchargement de Whisper impossible : %s", exc)

    def auto_langs(self) -> list[str]:
        """Langues nationales que l'on sait reconnaître automatiquement."""
        return [l for l in ("ln", "sw") if self.supports(l)]

    def detect_and_transcribe(self, path: Path) -> tuple[Optional[str], Optional[str]]:
        """(langue, texte) : quelle langue nationale l'utilisateur a-t-il parlée ?"""
        langs = self.auto_langs()
        if not langs:
            return None, None
        try:
            if all(self._engine(l) is self.mms for l in langs):
                return self.mms.detect(load_audio(path), langs)
            text = self.transcribe(path, langs[0])
            return (langs[0], text) if text else (None, None)
        except Exception as exc:
            log.warning("Détection de langue impossible : %s", exc)
            return None, None


recognizer = SpeechRecognizer()
