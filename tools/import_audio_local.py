"""Fichiers audio locaux (MP3 de cours, dessins animés, messages…) -> clips du dataset, pré-transcrits.

  python tools/import_audio_local.py "D:/New Okapi"                 # découpe tout le dossier
  python tools/import_audio_local.py --transcribe                   # pré-transcrit les clips découpés

Même format que tools/cut_lua_videos.py : dataset/clips/<id>/metadata.jsonl, un clip par phrase.
Champs ajoutés par la pré-transcription (automatiques, à relire avant tout usage) :
  asr_fr                Whisper français (explications des cours bilingues)
  asr_ln / asr_lua   ce que la reconnaissance de la langue entend
  conf_nat              confiance de la reconnaissance de la langue (MMS), 0 à 1
Le tetela (tll) n'est pas une langue du site : ses clips sont rangés pour plus tard.
"""
import json
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cut_lua_videos import PAD_S, speech_segments  # noqa: E402
from cut_videos import CLIPS, RAW, ROOT  # noqa: E402

# début du nom de fichier -> (identifiant, langue, cours bilingue avec du français ?)
FILES = {
    "Apprendre_le_Lingala": ("local-ln-phrases-simples", "ln", True),
    "LEÇON_9": ("local-ln-lecon-09-negation", "ln", True),
    "LEÇON_10": ("local-ln-lecon-10-verbes", "ln", True),
    "100 phrases de base": ("local-ln-100-phrases", "ln", True),
    "100_adverbes": ("local-ln-100-adverbes", "ln", True),
    "200_VERBES": ("local-ln-200-verbes", "ln", True),
    "Apprenez_le_Tshiluba": ("local-lua-5-minutes", "lua", True),
    "Dessin animé": ("local-lua-dessin-anime", "lua", False),
    "Tshiluba_Express": ("local-lua-diikala-couleurs", "lua", True),
    "Tshiluba_tshia_lukasa": ("local-lua-lukasa-17", "lua", True),
    "[TSHILUBA]": ("local-lua-masque", "lua", False),
    "Apprendre_à_compter": ("local-tll-compter", "tll", True),
    "🌍🎉_Apprends_les_mois": ("local-tll-mois", "tll", True),
}
NAT_FIELD = {"ln": "lingala", "lua": "tshiluba", "tll": "tetela"}


SKIP = ("LES_ADVERBES_LINGALA",)   # même enregistrement que « 100_adverbes »


def cut(path: Path) -> int:
    if path.name.startswith(SKIP):
        return 0
    found = next((v for k, v in FILES.items() if path.name.startswith(k)), None)
    if not found:
        print(f"fichier inconnu, ajoutez-le à FILES : {path.name}")
        return 0
    cid, lang, bilingual = found
    out, raw = CLIPS / cid, RAW / cid
    if (out / "metadata.jsonl").exists():
        print(f"[{cid}] déjà découpé, ignoré")
        return 0
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(path),
                    "-ar", "16000", "-ac", "1", str(raw / "audio.wav")], check=True)
    with wave.open(str(raw / "audio.wav"), "rb") as src:
        rate, params = src.getframerate(), src.getparams()
        pcm = np.frombuffer(src.readframes(src.getnframes()), dtype=np.int16)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for st, en in speech_segments(pcm.astype(np.float32) / 32768, rate):
        a, b = max(0, int((st - PAD_S) * rate)), min(len(pcm), int((en + PAD_S) * rate))
        name = f"{cid}_{len(rows) + 1:04d}.wav"
        with wave.open(str(out / name), "wb") as dst:
            dst.setparams(params)
            dst.writeframes(pcm[a:b].tobytes())
        rows.append({"audio": f"clips/{cid}/{name}", "video_id": cid, "title": path.stem,
                     "start": round(a / rate, 2), "end": round(b / rate, 2), "lang": lang,
                     "bilingue": bilingual, NAT_FIELD[lang]: "", "francais": "", "needs_review": True})
    save(out / "metadata.jsonl", rows)
    print(f"[{cid}] {len(rows)} clips  ({path.name})")
    return len(rows)


def save(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load(audio: str) -> np.ndarray:
    with wave.open(str(ROOT / "dataset" / audio), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def transcribe() -> None:
    sys.path.insert(0, str(ROOT / "backend"))
    from app.services.speech import MMSRecognizer, TshilubaRecognizer
    metas = [CLIPS / v[0] / "metadata.jsonl" for v in FILES.values()]
    data = {p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] for p in metas if p.exists()}

    import os

    import torch
    # faster-whisper cherche cublas64_12.dll : celle livrée avec PyTorch convient
    os.environ["PATH"] = str(Path(torch.__file__).parent / "lib") + os.pathsep + os.environ["PATH"]
    from faster_whisper import WhisperModel
    fr = WhisperModel("small", device="cuda", compute_type="int8")
    for p, rows in data.items():
        if rows and rows[0]["bilingue"]:
            for r in rows:
                if "asr_fr" not in r:
                    segs, _ = fr.transcribe(load(r["audio"]), language="fr", beam_size=3, temperature=0.0,
                                            condition_on_previous_text=False)
                    r["asr_fr"] = " ".join(s.text.strip() for s in segs)
            save(p, rows)
        print(f"[{p.parent.name}] français : fait", flush=True)
    del fr

    lua, mms = TshilubaRecognizer(), MMSRecognizer()
    for lang in ("lua", "ln"):   # tetela : aucun modèle de reconnaissance connu (absent de MMS)
        for p, rows in data.items():
            if not rows or rows[0]["lang"] != lang:
                continue
            for r in rows:
                if f"asr_{lang}" in r:
                    continue
                if lang == "lua":
                    r["asr_lua"] = lua.transcribe_array(load(r["audio"])) or ""
                else:
                    text, conf = mms.transcribe_code(load(r["audio"]), "lin")
                    r[f"asr_{lang}"], r["conf_nat"] = text, round(conf, 3)
            save(p, rows)
            print(f"[{p.parent.name}] {lang} : fait", flush=True)
        if lang == "lua":
            lua.move("cpu")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--transcribe"]:
        transcribe()
    else:
        print("total :", sum(cut(f) for f in sorted(Path(sys.argv[1]).glob("*.mp3"))), "clips")
