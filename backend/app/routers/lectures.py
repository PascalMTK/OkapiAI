"""Lectures à voix haute, pour entraîner la voix et l'écoute du kikongo (page /enregistrer.html)."""
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..config import LECTURES_DIR, MAX_AUDIO_BYTES
from ..database import get_db
from ..models import Lecture, User
from ..security import get_current_user
from ..services import lectures

router = APIRouter(prefix="/api/lectures", tags=["lectures"])


def _sentence(lang: str, key: str) -> dict:
    s = lectures.sentences(lang).get(key)
    if s is None:
        raise HTTPException(404, "Phrase introuvable")
    return s


def _mine(db: Session, user: User, lecture_id: int) -> Lecture:
    r = db.get(Lecture, lecture_id)
    if r is None or r.user_id != user.id:
        raise HTTPException(404, "Enregistrement introuvable")
    return r


def _progress(db: Session, user: User, lang: str) -> dict:
    n, seconds = db.execute(select(func.count(Lecture.id), func.coalesce(func.sum(Lecture.seconds), 0.0)).where(
        Lecture.user_id == user.id, Lecture.lang == lang, Lecture.audio_path.is_not(None))).one()
    return {"count": n, "seconds": round(seconds, 1)}


@router.get("/next")
def next_sentences(lang: str = "kg", user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if lang not in lectures.SOURCES:
        raise HTTPException(400, "Pas encore de phrases à lire dans cette langue")
    done = set(db.scalars(select(Lecture.sentence_key).where(Lecture.user_id == user.id, Lecture.lang == lang)))
    return {"progress": _progress(db, user, lang), "sentences": lectures.next_for(lang, user.id, done)}


@router.post("")
async def add(lang: str = Form(...), key: str = Form(...), consent: bool = Form(False),
              voice_consent: bool = Form(False), audio: UploadFile = File(...),
              user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """`consent` : entraîner l'écoute (obligatoire). `voice_consent` : aussi créer une voix de synthèse."""
    if not consent:
        raise HTTPException(400, "Votre accord est nécessaire pour garder l'enregistrement")
    s = _sentence(lang, key)
    data = await audio.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Fichier audio trop volumineux (max 10 Mo)")
    try:
        flac, seconds = lectures.check_audio(data)
    except lectures.BadRecording as exc:
        raise HTTPException(422, str(exc))
    name = f"{uuid.uuid4().hex}.flac"
    (LECTURES_DIR / name).write_bytes(flac)
    row = Lecture(user_id=user.id, lang=lang, sentence_key=key, text=s["text"], audio_path=name,
                  seconds=seconds, voice_consent=voice_consent)
    db.add(row)
    try:
        db.commit()
    except IntegrityError:          # double clic : la phrase est déjà lue
        db.rollback()
        (LECTURES_DIR / name).unlink(missing_ok=True)
        raise HTTPException(409, "Vous avez déjà traité cette phrase")
    return {"id": row.id, "progress": _progress(db, user, lang)}


@router.post("/flag")
def flag(lang: str = Form(...), key: str = Form(...), user: User = Depends(get_current_user),
         db: Session = Depends(get_db)):
    """« Cette phrase est incorrecte » : elle n'est plus proposée à cette personne et reste à relire."""
    db.add(Lecture(user_id=user.id, lang=lang, sentence_key=key, text=_sentence(lang, key)["text"]))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Vous avez déjà traité cette phrase")
    return {"ok": True}


@router.get("/mine")
def mine(lang: str = "kg", limit: int = 20, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Lecture).where(Lecture.user_id == user.id, Lecture.lang == lang,
                                            Lecture.audio_path.is_not(None))
                      .order_by(Lecture.id.desc()).limit(max(1, min(limit, 2000))))
    return [{"id": r.id, "text": r.text, "seconds": round(r.seconds, 1)} for r in rows]


@router.get("/{lecture_id}/audio")
def audio_of(lecture_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    r = _mine(db, user, lecture_id)
    if not r.audio_path or not (LECTURES_DIR / r.audio_path).exists():
        raise HTTPException(404, "Audio introuvable")
    return FileResponse(LECTURES_DIR / r.audio_path, media_type="audio/flac")


@router.delete("/{lecture_id}")
def delete(lecture_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """La personne retire son enregistrement : le fichier est effacé, la phrase lui est reproposée."""
    r = _mine(db, user, lecture_id)
    lang, path = r.lang, r.audio_path
    db.delete(r)
    db.commit()
    if path:
        (LECTURES_DIR / path).unlink(missing_ok=True)
    return {"progress": _progress(db, user, lang)}
