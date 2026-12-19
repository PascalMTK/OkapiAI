"""Test du flux complet : contributions -> seuil de 10 -> admin -> dataset d'entraînement.

Lancer depuis backend/ :  python -m pytest tests -q   (ou  python tests/test_flow.py)
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["OKAPI_DATA_DIR"] = tempfile.mkdtemp(prefix="okapi_test_")
os.environ["OKAPI_MIN_SIMILAR"] = "10"  # le scénario ci-dessous fait voter 10 personnes
os.environ["OKAPI_LLM_ENABLED"] = "0"  # jamais d'appel réseau pendant les tests
os.environ["OKAPI_ENV_FILE"] = os.path.join(os.environ["OKAPI_DATA_DIR"], "aucun.env")  # pas les vraies clés
os.environ["OKAPI_MODEL_DIR"] = os.path.join(os.environ["OKAPI_DATA_DIR"], "no-model")
os.environ["OKAPI_VOICE_WARMUP"] = "0"  # pas de chargement des modèles vocaux pendant les tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.services import conversation  # noqa: E402


def _user(c, name):
    r = c.post("/api/auth/register", json={"username": name, "password": "secret123"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_full_flow():
    with TestClient(app) as c:
        admin = {"Authorization": "Bearer " + c.post(
            "/api/auth/login", json={"username": "admin", "password": "admin123"}).json()["token"]}
        users = [_user(c, f"user{i}") for i in range(10)]
        item = {"source_lang": "ln", "source_text": "Mbote na yo", "target_lang": "fr",
                "target_text": "Bonjour à toi"}

        # Inconnu avant validation
        assert c.post("/api/translate", json={"text": "Mbote na yo", "source_lang": "ln",
                                              "target_lang": "fr"}).json()["translation"] is None

        # La même personne ne vote qu'une fois : les envois suivants sont refusés
        r = c.post("/api/contributions/text", json=item, headers=users[0])
        assert r.json()["support"] == 1
        pid = r.json()["proposition_id"]
        for again in (item, {**item, "source_text": "mbote na yo !"}):
            r2 = c.post("/api/contributions/text", json=again, headers=users[0])
            assert r2.status_code == 409, r2.text
        assert c.post(f"/api/contributions/proposals/{pid}/confirm", headers=users[0]).status_code == 409
        props = c.get("/api/contributions/proposals", headers=users[0]).json()
        assert next(p for p in props if p["id"] == pid)["voted"] is True
        assert next(p for p in c.get("/api/contributions/proposals", headers=users[1]).json()
                    if p["id"] == pid)["voted"] is False

        # 8 autres personnes, avec variantes proches (ponctuation / casse / faute légère)
        variants = ["mbote na yo!", "Mbote na yo.", "MBOTE NA YO", "Mbote na yo", "Mbote na yo",
                    "Mbote na yoo", "Mbote na yo", "Mbote na yo"]
        for h, v in zip(users[1:9], variants):
            r = c.post("/api/contributions/text", json={**item, "source_text": v}, headers=h)
        assert r.json()["support"] == 9 and r.json()["status"] == "collecte"

        pid = r.json()["proposition_id"]
        # Avant le seuil, l'admin la voit déjà dans « En collecte »
        assert pid in [p["id"] for p in c.get("/api/admin/propositions?status=collecte", headers=admin).json()]

        # 10e personne confirme via la liste des propositions, une seule fois
        r = c.post(f"/api/contributions/proposals/{pid}/confirm", headers=users[9])
        assert r.json()["status"] == "en_attente_admin", r.json()
        assert c.post(f"/api/contributions/proposals/{pid}/confirm", headers=users[9]).status_code in (404, 409)

        pending = c.get("/api/admin/propositions", headers=admin).json()
        assert [p["id"] for p in pending] == [pid]

        # Un non-admin ne peut pas approuver
        assert c.post(f"/api/admin/propositions/{pid}/approve", headers=users[0]).status_code == 403

        assert c.post(f"/api/admin/propositions/{pid}/approve", headers=admin).status_code == 200

        # Traduction dans les deux sens depuis le dataset d'entraînement
        t = c.post("/api/translate", json={"text": "mbote na yo", "source_lang": "ln", "target_lang": "fr"}).json()
        assert t["translation"] == "Bonjour à toi" and t["method"] == "dataset"
        t = c.post("/api/translate", json={"text": "Bonjour à toi", "source_lang": "fr", "target_lang": "ln"}).json()
        assert t["translation"] == "Mbote na yo"

        # Une contribution sans rapport crée une nouvelle proposition
        r = c.post("/api/contributions/text", headers=users[0], json={
            "source_lang": "sw", "source_text": "Habari yako", "target_lang": "fr", "target_text": "Comment vas-tu"})
        assert r.json()["proposition_id"] != pid and r.json()["support"] == 1

        stats = c.get("/api/admin/stats", headers=admin).json()
        assert stats["dataset_entrainement"] == 1 and stats["dataset_collecte"] == 11

        # Validation anticipée : l'admin peut approuver une proposition encore en collecte
        early = r.json()["proposition_id"]
        assert c.post(f"/api/admin/propositions/{early}/approve", headers=admin).status_code == 200
        assert c.post(f"/api/admin/propositions/{early}/approve", headers=admin).status_code == 400
        assert c.get("/api/admin/stats", headers=admin).json()["dataset_entrainement"] == 2
        assert "ai_providers" not in c.get("/api/features").json()

        assert c.get("/api/learn/cards?lang=ln").json()[0]["meaning"] == "Bonjour à toi"
        assert "Mbote na yo" in c.get("/api/admin/export/entrainement.jsonl", headers=admin).text


def test_voice_contribution_and_audio_access():
    with TestClient(app) as c:
        h = _user(c, "voixuser")
        other = _user(c, "autre")
        fake = ("a.webm", b"\x1a\x45\xdf\xa3fake-webm", "audio/webm")
        r = c.post("/api/contributions/voice", headers=h, files={"audio": fake}, data={
            "source_lang": "lua", "source_text": "Moyo webe", "target_lang": "fr", "target_text": "Bonjour"})
        assert r.status_code == 200, r.text
        mine = c.get("/api/contributions/mine", headers=h).json()
        url = mine[0]["audio_url"]
        assert mine[0]["kind"] == "voix" and url
        tok_h = h["Authorization"].split()[1]
        tok_o = other["Authorization"].split()[1]
        assert c.get(url).status_code == 403                      # non validée -> privée
        assert c.get(f"{url}?token={tok_o}").status_code == 403   # autre utilisateur
        assert c.get(f"{url}?token={tok_h}").status_code == 200   # propriétaire

        # Une 2e voix sur la même proposition est refusée (un seul vote)
        r = c.post("/api/contributions/voice", headers=h, files={"audio": fake}, data={
            "source_lang": "lua", "source_text": "Moyo webe", "target_lang": "fr", "target_text": "Bonjour"})
        assert r.status_code == 409, r.text

        # Ajouter sa voix à un vote texte ne crée pas de 2e vote
        item = {"source_lang": "lua", "source_text": "Wewe biani", "target_lang": "fr", "target_text": "Comment vas-tu"}
        assert c.post("/api/contributions/text", json=item, headers=other).status_code == 200
        r = c.post("/api/contributions/voice", headers=other, files={"audio": fake}, data=item)
        assert r.status_code == 200 and r.json()["support"] == 1, r.text
        mine_o = c.get("/api/contributions/mine", headers=other).json()
        assert len(mine_o) == 1 and mine_o[0]["kind"] == "voix"

        r = c.post("/api/contributions/voice", headers=h, files={"audio": ("x.txt", b"hi", "text/plain")},
                   data={"source_lang": "lua", "source_text": "a", "target_lang": "fr", "target_text": "b"})
        assert r.status_code == 400


def _admin(c):
    return {"Authorization": "Bearer " + c.post(
        "/api/auth/login", json={"username": "admin", "password": "admin123"}).json()["token"]}


def test_conversation_dialogue_and_ai():
    with TestClient(app) as c:
        admin = _admin(c)
        users = [_user(c, f"conv{i}") for i in range(10)]
        dlg = {"kind": "dialogue", "source_lang": "ln", "source_text": "Ozali malamu?",
               "target_lang": "ln", "target_text": "Ee, nazali malamu. Na yo?"}

        # Message inconnu (sans IA) : le bot demande qu'on lui apprenne la réponse
        r = c.post("/api/converse", json={"lang": "ln", "message": "Motuka na yo ezali langi nini?"}).json()
        assert r["reply"] is None and "Apprenez-moi" in r["hint"]

        # Échange de base : le bot répond dans la langue, avec la traduction française
        r = c.post("/api/converse", json={"lang": "ln", "message": "Ozali malamu?"}).json()
        assert r["method"] == "base" and r["reply"].startswith("Nazali malamu") and r["reply_fr"]

        # dialogue dans deux langues différentes : refusé ; conversation en français : refusée
        bad = {**dlg, "target_lang": "fr"}
        assert c.post("/api/contributions/text", json=bad, headers=users[0]).status_code == 400
        assert c.post("/api/converse", json={"lang": "fr", "message": "salut"}).status_code == 400

        for h in users:
            r = c.post("/api/contributions/text", json=dlg, headers=h)
        assert r.json()["status"] == "en_attente_admin" and r.json()["kind"] == "dialogue"
        pid = r.json()["proposition_id"]
        pending = c.get("/api/admin/propositions", headers=admin).json()
        assert any(p["id"] == pid and p["kind"] == "dialogue" for p in pending)
        assert c.post(f"/api/admin/propositions/{pid}/approve", headers=admin).status_code == 200

        r = c.post("/api/converse", json={"lang": "ln", "message": "ozali malamu"}).json()
        assert r["reply"] == "Ee, nazali malamu. Na yo?" and r["method"] == "dataset"

        # les dialogues ne polluent ni la traduction ni l'apprentissage
        t = c.post("/api/translate", json={"text": "Ozali malamu?", "source_lang": "ln", "target_lang": "fr"}).json()
        assert t["method"] != "dataset"
        assert all(card["text"] != "Ozali malamu?" for card in c.get("/api/learn/cards?lang=ln&limit=50").json())

        # IA simulée : reçoit les exemples validés, répond dans la langue
        seen = {}

        def fake_reply(lang, message, history, examples, voice=False):
            seen.update(lang=lang, history=history, examples=examples)
            return {"reply": "Nazali malamu mingi", "reply_fr": "Je vais très bien"}

        orig_enabled, orig_reply = conversation.claude_chat.enabled, conversation.claude_chat.reply
        conversation.claude_chat.enabled = lambda: True
        conversation.claude_chat.reply = fake_reply
        try:
            r = c.post("/api/converse", json={"lang": "ln", "message": "Mbote, ozali malamu mingi?",
                                              "history": [{"role": "user", "text": "Mbote"},
                                                          {"role": "assistant", "text": "Mbote na yo"}]}).json()
        finally:
            conversation.claude_chat.enabled, conversation.claude_chat.reply = orig_enabled, orig_reply
        assert r["method"] == "ia" and r["reply"] == "Nazali malamu mingi" and r["reply_fr"] == "Je vais très bien"
        assert "erreurs" in r["hint"] and seen["lang"] == "ln" and len(seen["history"]) == 2
        assert any("Ozali malamu?" in e["texte"] for e in seen["examples"])
        # l'IA reçoit aussi des phrases de lingala correct du corpus LRSC
        assert any("LRSC" in e["sens"] for e in seen["examples"]), seen["examples"]


def test_word_meaning():
    from app.services.conversation import parse_word_question
    assert parse_word_question("Que veut dire ndako ?") == ("sens", "ndako")
    assert parse_word_question("C'est quoi le mot « mwasi » ?") == ("sens", "mwasi")
    assert parse_word_question("Ndako elingi koloba nini?") == ("sens", "ndako")
    assert parse_word_question("Signification de mbote en lingala") == ("sens", "mbote")
    assert parse_word_question("Comment dit-on maison en lingala ?") == ("traduire", "maison")
    assert parse_word_question("Mbote, ozali malamu?") is None

    with TestClient(app) as c:
        ask = lambda msg: c.post("/api/converse", json={"lang": "ln", "message": msg}).json()
        r = ask("Que veut dire ndako ?")
        assert r["method"] == "lexique" and "elingi koloba" in r["reply"] and "maison" in r["reply"], r
        assert "signifie" in r["reply_fr"] and r["word"]["meanings"][0]["word"] == "ndáko"

        r = ask("ndako")  # mot seul
        assert r["method"] == "lexique" and "maison" in r["reply"]
        # exemple d'usage tiré du corpus LRSC (avec l'enregistrement s'il est présent sur le disque)
        assert r["example"] and "ndako" in r["example"]["text"] and "LRSC" in r["example"]["source"]
        if r["example"]["audio_url"]:
            audio = c.get(r["example"]["audio_url"])
            assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"
        assert c.get("/api/corpus/audio/../../.env").status_code == 404  # pas d'accès hors du corpus
        assert c.get("/api/corpus/audio/train/..%2F..%2Fmetadata.jsonl").status_code == 404

        r = ask("mbɔ́tɛ elingi koloba nini?")  # avec les tons
        assert r["method"] == "lexique" and "bonjour" in r["reply"]

        # « comment dit-on X » : la traduction seule, en écriture courante (les tons à part)
        r = ask("Comment dit-on maison en lingala ?")
        assert r["method"] == "lexique" and r["kind"] == "traduction" and r["reply"] == "Ndako", r
        from app.services.tts import synthesizer
        assert r["pron"] == "ndáko" and bool(r["tts_url"]) == synthesizer.supports("ln")   # voix non installées en CI

        # « comment dit-on merci », aussi demandé en lingala : l'usage courant (matondo), pas l'emprunt rare
        for q in ("Ndenge nini nakoloba 'merci' na lingala?", "merci en lingala c'est quoi ?"):
            r = ask(q)
            assert r["method"] == "lexique" and r["reply"] == "Matondo", r

        # écrit simplement en français : la traduction, pas une conversation
        for q, want in (("bonjour", "Mbote"), ("argent", "Mbongo"), ("rivière", "Ebale"), ("le marché", "Zando")):
            r = ask(q)
            assert r["kind"] == "traduction" and r["reply"] == want, r
        r = ask("mbote")   # du lingala : on converse
        assert r.get("kind") != "traduction", r
        # swahili, kikongo (sans vocabulaire) : seuls des mots français connus déclenchent la traduction
        from app.services.conversation import looks_french
        assert not looks_french("sw", "habari yako") and not looks_french("kg", "mbote")
        assert looks_french("sw", "je vais au marché") and looks_french("kg", "merci")
        r = ask("ndako na lingala ezali nini ?")  # déjà du lingala : on donne son sens
        assert r["method"] == "lexique" and "maison" in r["reply"], r

        # une longue conversation (plus de 20 tours, une ancienne réponse très longue) ne doit pas échouer
        long_history = [{"role": "user" if i % 2 == 0 else "assistant", "text": "mbote " * 300} for i in range(30)]
        r = c.post("/api/converse", json={"lang": "ln", "message": "Okei wapi?", "history": long_history})
        assert r.status_code == 200 and "kokende wapi" in r.json()["reply"], r.text

        r = ask("Que veut dire xqzwv ?")  # mot inconnu : réponse en lingala, pas d'invention
        assert r["method"] == "inconnu" and r["reply"].startswith("Nayebi naino")

        # Un mot validé par la communauté passe avant le dictionnaire
        users = [_user(c, f"mot{i}") for i in range(10)]
        item = {"source_lang": "ln", "source_text": "matondi", "target_lang": "fr", "target_text": "merci"}
        for h in users:
            r2 = c.post("/api/contributions/text", json=item, headers=h)
        pid = r2.json()["proposition_id"]
        assert c.post(f"/api/admin/propositions/{pid}/approve", headers=_admin(c)).status_code == 200
        r = ask("que signifie matondi")
        assert r["method"] == "dataset" and "merci" in r["reply"]


def test_voice_live_conversation():
    """Voix live : langue détectée, réponse dans cette langue, avec une voix à écouter."""
    from app.routers import chat as chat_router
    from app.services.tts import synthesizer

    rec, syn = chat_router.recognizer, synthesizer
    saved = (rec.detect_and_transcribe, rec.auto_langs, rec.transcribe, rec.supports, syn.supports, syn.synthesize)
    wav = Path(os.environ["OKAPI_DATA_DIR"]) / "fake.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt ")
    try:
        rec.auto_langs = lambda: ["ln", "sw"]
        rec.detect_and_transcribe = lambda path: ("sw", "habari yako")
        rec.supports = lambda lang: lang in ("ln", "sw")
        rec.transcribe = lambda path, lang: "mbote"
        syn.supports = lambda lang: lang in ("ln", "sw")
        syn.synthesize = lambda text, lang, voice=None: wav if lang in ("ln", "sw") else None
        fake = ("a.webm", b"\x1a\x45\xdf\xa3fake-webm", "audio/webm")
        with TestClient(app) as c:
            caps = c.get("/api/voice/capabilities").json()
            assert caps["auto_detect"] == ["ln", "sw"] and "ln" in caps["tts"]

            # détection automatique : l'utilisateur parle swahili -> OkapiAI répond en swahili
            r = c.post("/api/voice/converse", files={"audio": fake}, data={"lang": "auto"}).json()
            assert r["lang"] == "sw" and r["transcript"] == "habari yako"
            assert r["answer"]["method"] == "base" and r["answer"]["reply"].startswith("Nzuri")
            assert r["answer"]["tts_url"].startswith("/api/tts?lang=sw&text=")

            # voix live en 2 étapes : transcription d'abord, puis réponse (voice=true)
            t = c.post("/api/voice/transcribe", files={"audio": fake}, data={"lang": "auto"}).json()
            assert t["transcript"] == "habari yako" and t["lang"] == "sw" and t["answer"] is None
            r = c.post("/api/converse", json={"lang": t["lang"], "message": t["transcript"], "voice": True}).json()
            assert r["reply"].startswith("Nzuri") and r["tts_url"]

            # langue choisie : lingala
            r = c.post("/api/voice/converse", files={"audio": fake}, data={"lang": "ln"}).json()
            assert r["lang"] == "ln" and r["answer"]["reply"].startswith("Mbote")
            audio = c.get(r["answer"]["tts_url"])
            assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"

            # ouverture de la voix live : OkapiAI salue et pose une question, avec sa voix
            s = c.get("/api/voice/start", params={"lang": "auto"}).json()
            assert s["lang"] == "ln" and s["reply"].endswith("?") and s["tts_url"] and s["asr"] is True
            assert s["retry"]["sw"]["reply"] and s["retry"]["ln"]["tts_url"]

            # en voix live, l'IA reçoit la consigne « réponses courtes qui relancent l'échange »
            seen = {}

            def fake_ai(lang, message, history, examples, voice=False):
                seen["voice"] = voice
                return {"reply": "Ezali malamu. Yo olingaka nini ?", "reply_fr": "C'est bien. Et toi, qu'aimes-tu ?"}

            orig = conversation.claude_chat.enabled, conversation.claude_chat.reply
            conversation.claude_chat.enabled, conversation.claude_chat.reply = (lambda: True), fake_ai
            rec.transcribe = lambda path, lang: "Motuka na ngai ebebi lobi"
            try:
                r = c.post("/api/voice/converse", files={"audio": fake}, data={"lang": "ln"}).json()
            finally:
                conversation.claude_chat.enabled, conversation.claude_chat.reply = orig
            assert r["answer"]["method"] == "ia" and seen["voice"] is True

            # pas de voix pour le kikongo : pas d'URL, et /api/tts répond 404
            r = c.post("/api/converse", json={"lang": "kg", "message": "mbote"}).json()
            assert r.get("tts_url") is None
            assert c.get("/api/tts", params={"lang": "kg", "text": "mbote"}).status_code == 404
    finally:
        (rec.detect_and_transcribe, rec.auto_langs, rec.transcribe, rec.supports, syn.supports, syn.synthesize) = saved


def test_free_ai_relay():
    """Gemini atteint sa limite gratuite (429) -> 2e modèle Gemini -> Groq ; puis Gemini est mis de côté."""
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from app.services import llm

    calls = []

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = _json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            service = self.path.split("/")[1]
            calls.append((service, self.headers["Authorization"], body["model"]))
            if service.startswith("gemini"):
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b'{"error": "quota"}')
                return
            content = 'Voici : {"reply": "Nazali malamu, bongo yo?", "reply_fr": "Je vais bien, et toi ?"}'
            payload = _json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    env = {"GEMINI_API_KEY": "g-key", "GROQ_API_KEY": "q-key",
           "OKAPI_GEMINI_BASE_URL": f"http://127.0.0.1:{port}/gemini",
           "OKAPI_GEMINI_BACKUP_BASE_URL": f"http://127.0.0.1:{port}/gemini-secours",
           "OKAPI_GROQ_BASE_URL": f"http://127.0.0.1:{port}/groq",
           "OKAPI_LLM_PROVIDERS": "gemini,groq", "OKAPI_LLM_ENABLED": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        chain = llm.LLMChain()
        assert chain.names() == ["Gemini", "Gemini (secours)", "Groq"]
        r = chain.reply("ln", "Ozali malamu?", [], [])
        assert r == {"reply": "Nazali malamu, bongo yo?", "reply_fr": "Je vais bien, et toi ?"}
        assert chain.last_provider == "Groq"
        assert [c[0] for c in calls] == ["gemini", "gemini-secours", "groq"]
        assert calls[0][1] == "Bearer g-key" and calls[2][2] == "openai/gpt-oss-120b"
        # Gemini limité : il est mis de côté, le message suivant va directement à Groq
        chain.reply("ln", "Sango nini?", [], [])
        assert [c[0] for c in calls] == ["gemini", "gemini-secours", "groq", "groq"]
        # aucune clé -> aucune IA
        for k in ("GEMINI_API_KEY", "GROQ_API_KEY"):
            os.environ.pop(k)
        assert llm.LLMChain().enabled() is False
    finally:
        server.shutdown()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert llm.parse_reply("Mbote!") == {"reply": "Mbote!", "reply_fr": None}
    assert llm.parse_reply('{"reply": ') is None


def test_learner_hearing():
    """Un apprenant qui prononce mal est compris ; une phrase correcte n'est pas modifiée."""
    from app.services.hearing import hearing
    fixed = {"bote ozali maramu": "mbote ozali malamu", "nazali na njala": "nazali na nzala",
             "kinchasa ezali kitoko": "kinshasa ezali kitoko", "matondo mingui": "matondo mingi",
             "limbissa ngai": "limbisa ngai"}
    for heard, meant in fixed.items():
        assert hearing.correct(heard)["text"] == meant, (heard, hearing.correct(heard))
    for ok in ("tolei malamu", "nakolia fufu na madesu", "alingaki ngai", "nazali koyekola na universite",
               "olingi tosolola likambo nini lelo"):
        r = hearing.correct(ok)
        assert r["text"] == ok and not r["fixes"], (ok, r)
    # tshiluba : mêmes principes (tsh/c, l/d devant i, r/l, nz/z)
    from app.services.hearing import for_lang
    lua = for_lang("lua")
    for heard, meant in {"tuasakidila bikore": "tuasakidila bikole", "lina dyebe nganyi": "dina diebe nganyi",
                         "shara bimpe": "shala bimpe"}.items():
        assert lua.correct(heard)["text"] == meant, (heard, lua.correct(heard))
    assert lua.correct("moyo udi muimpe")["text"] == "moyo udi muimpe"


def test_dataset_recordings():
    """Sous une réponse, des phrases enregistrées du dataset, dans la bonne langue (corpus présents)."""
    from app.services import recordings
    from app.services.corpus import corpus
    from app.database import SessionLocal
    db = SessionLocal()
    try:
        assert recordings.for_message(db, "sw", "") == []
        if corpus.size():  # LRSC présent (audio non versionné : peut manquer sur une autre machine)
            for r in recordings.for_message(db, "ln", "mama azali kolamba bilei", k=3):
                assert r["text"] and r["source"]
    finally:
        db.close()


def test_phrase_translation_and_voices():
    """« je vais au marché en lingala » = demande de traduction (rien d'autre) ; une conversation n'en est pas une.
    Les mots balisés <fr>…</fr> sont dits par la voix française, sans balises à l'écran."""
    from app.services.conversation import parse_phrase_request as p
    from app.services.tts import display_text, split_voices
    assert p("je vais au marché en lingala") == "je vais au marché"
    assert p("Traduis : il pleut beaucoup aujourd'hui") == "il pleut beaucoup aujourd'hui"
    assert p("comment dire j'ai faim en tshiluba ?") == "j'ai faim"
    assert p("ndenge nini balobaka nazali kokende na zando na lingala") == "nazali kokende na zando"
    for chat_msg in ("dis-moi quelque chose", "je parle en lingala", "on discute en lingala ?", "Mbote"):
        assert p(chat_msg) is None, chat_msg
    text = "« ndako » elingi koloba <fr>maison</fr>."
    assert display_text(text) == "« ndako » elingi koloba maison."
    assert [s["lang"] for s in split_voices(text, "ln")] == ["ln", "fr"]
    assert split_voices("Mbote !", "ln") == [{"lang": "ln", "text": "Mbote !"}]
    # une seule voix : les mots français sont réécrits comme ils se prononcent, le reste ne bouge pas
    from app.services.frenchspeak import for_national_voice, french_for_voice
    assert french_for_voice("bonjour") == "bojur" and french_for_voice("maison") == "mezo"
    assert for_national_voice("ezali <fr>maison</fr>.") == "ezali mezo."
    known_fr = {"voiture"}.__contains__
    assert for_national_voice("Tokokende na voiture", known_fr) == "Tokokende na vwatir"
    assert for_national_voice("Kinshasa ezali kitoko", lambda w: True) == "Kinshasa " + \
        " ".join(french_for_voice(w) for w in ("ezali", "kitoko"))   # nom propre laissé tel quel
    assert for_national_voice("Mbote na yo", None) == "Mbote na yo"


def test_gpu_released_during_training():
    """Le fichier d'entraînement n'est pris en compte que si son processus tourne encore."""
    import json as _json
    from app.services import gpu
    flag = gpu.TRAINING_FLAG
    if flag.exists():   # un vrai entraînement tourne : ne pas y toucher
        return
    flag.parent.mkdir(parents=True, exist_ok=True)
    try:
        flag.write_text(_json.dumps({"pid": os.getpid()}), encoding="utf-8")
        assert gpu.training_active() and gpu.preferred_device() == "cpu"
        flag.write_text(_json.dumps({"pid": 999999}), encoding="utf-8")   # entraînement planté
        assert not gpu.training_active()
        assert gpu.preferred_device("cuda") == "cuda"                      # choix imposé respecté
    finally:
        flag.unlink()


def test_current_lexicon():
    """Lexique courant (google/smol) : avant les mots rares du Wiktionnaire, après l'usage vérifié."""
    from app.services.lexicon import lexicon
    from app.services.vocab_lua import vocab_lua
    assert lexicon.reverse("hôtel")[0] == "hotele"          # et non « lingomba » (église)
    assert lexicon.reverse("église")[0] == "lingomba"
    assert vocab_lua.reverse("ordinateur")[0] == "ordinatere"


def test_course_lessons():
    """Phrases des cours audio : réponse directe, formes françaises, mots tshiluba conjugués."""
    from app.services.basics import basic_reply
    from app.services.frenchforms import candidates
    from app.services.parallels import Parallels, lessons_ln
    from app.services.vocab_lua import vocab_lua
    assert "manger" in candidates("mangeons")
    assert lessons_ln.get().exact("Je ne sais pas !")["nat"] == "Nayebi te"
    assert lessons_ln.get().exact("phrase jamais enseignée") is None
    near = lessons_ln.get().search("je veux te voir demain")
    assert any("komona yo" in p["nat"] for p in near), near
    assert Parallels([]).search("bonjour") == [] and Parallels([]).exact("bonjour") is None
    assert vocab_lua.reverse("bienvenue")[:2] == ["wafiki", "nuafiki"]
    assert "manger" in vocab_lua.describe("badia")["sens"]
    assert basic_reply("lua", "Malu kayi ?")


def test_no_language_mix():
    """Aucun mot français dans une réponse quand la langue a le sien ; citations et noms propres gardés."""
    from app.services.purity import purity
    clean = lambda lang, text, rw=None, msg="x": purity.clean(lang, msg, text, rw)[0]
    assert clean("ln", "Kende malamu na marché.") == "Kende malamu na zando."
    assert clean("ln", "Nakei na <fr>marché</fr>.") == "Nakei na zando."
    assert clean("lua", "Ndi nya ku marché.") == "Ndi nya ku tshisalu."
    assert clean("lua", "Udi musue tshinyi lelo ?") == "Udi musue tshinyi lelu ?"
    assert clean("sw", "Ninaenda na voiture.") == "Ninaenda na gari."
    for same in ("« ndako » elingi koloba « maison ».", "Nazali na Kinshasa na mama na ngai.", "Benga ngai na telefone."):
        assert clean("ln", same) == same
    assert clean("ln", "Balobaka <fr>maison</fr>.", msg="ndako na français ?") == "Balobaka <fr>maison</fr>."
    calls = []
    def rewrite(reply, words):
        calls.append(words)
        return {"reply": "Mokolo malamu na yo.", "reply_fr": "Bonne journée à vous."}
    assert purity.clean("ln", "x", "Bonne famille na yo.", rewrite) == ("Mokolo malamu na yo.", "Bonne journée à vous.")
    assert calls and "famille" in calls[0]
    assert clean("ln", "Bonne famille na yo.", lambda r, w: None)      # IA absente : pas d'erreur


def test_no_invented_words():
    """Un mot introuvable dans la langue fait relire la réponse ; la correction doit être meilleure."""
    from app.services import conversation
    from app.services.purity import purity
    if not purity.invented("lua", "kurantsha"):
        return                                   # corpus absents sur cette machine
    assert purity.invented("lua", "Udi musue kurantsha tshinyi lelu ku tshisalu ?") == ["kurantsha"]
    assert purity.invented("lua", "Udi musue kusumba tshinyi lelu ku tshisalu ?") == []
    assert purity.invented("lua", "Ndi mua kukuambuluisha.") == []      # verbe connu + complément
    assert purity.invented("ln", "Olingi kosomba nini na zando ?") == []
    assert purity.invented("sw", "neno lisilojulikana") == []         # vocabulaire trop petit pour juger
    orig = conversation.claude_chat.repair
    try:
        good = {"reply": "Udi musue kusumba tshinyi ?", "reply_fr": "Que voulez-vous acheter ?"}
        conversation.claude_chat.repair = lambda *a: good
        assert conversation.polish("lua", "x", "Udi musue kurantsha tshinyi ?", "Que voulez-vous acheter ?") == \
            (good["reply"], good["reply_fr"])
        conversation.claude_chat.repair = lambda *a: {"reply": "Udi musue kurantsha blabliko ?", "reply_fr": "?"}
        assert conversation.polish("lua", "x", "Udi musue kurantsha tshinyi ?", "f")[0] == "Udi musue kurantsha tshinyi ?"
    finally:
        conversation.claude_chat.repair = orig


def test_style_examples_by_language():
    """Les exemples de ton en lingala ne sont pas montrés à l'IA dans les autres langues."""
    from app.services.llm import build_messages
    assert "Pema moke" in build_messages("ln", "x", [], [])[0]
    for lang in ("lua", "sw", "kg"):
        system = build_messages(lang, "x", [], [])[0]
        assert "Pema moke" not in system and "Reposez-vous un peu" in system


def test_course_review():
    """Une phrase de cours relue par un locuteur l'emporte ; une phrase rejetée disparaît."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from extraire_cours import apply_reviews, read_pairs
    pairs = read_pairs("# note\n@local-ln-x\n1|Je sais|Nayebi\n2|Je viens|Nayei\n3|Je dors|Nalali")
    clips = {"local-ln-x": [{"lang": "ln", "needs_review": True, "lingala": "", "francais": ""},
                            {"lang": "ln", "needs_review": False, "lingala": "Nazoya", "francais": "Je viens"},
                            {"lang": "rejet", "needs_review": False, "lingala": "", "francais": ""}]}
    out = apply_reviews(pairs, clips)
    assert [(r["nat"], r["needs_review"]) for r in out] == [("Nayebi", True), ("Nazoya", False)]
    try:
        read_pairs("@local-ln-x\n1|sans traduction")
        assert False, "ligne mal formée acceptée"
    except ValueError as exc:
        assert "ligne 2" in str(exc)


def test_kikongo():
    """Kikongo ya leta : échanges de base, dictionnaire, formes verbales, phrases parallèles, contrôle."""
    from app.services.basics import basic_reply
    from app.services.hearing import for_lang
    from app.services.purity import purity
    from app.services.vocab_kg import vocab_kg
    words, sentences = vocab_kg.size()
    assert words > 2000 and sentences > 2000
    assert vocab_kg.reverse("marché")[0] == "zandu" and vocab_kg.reverse("le travail")[0] == "kisalu"
    assert "acheter" in vocab_kg.describe("sumbaka")["sens"]
    assert vocab_kg.examples_for("je veux acheter des bananes")
    assert basic_reply("kg", "Ebwe ?") and basic_reply("kg", "Zina na nge nani ?")
    assert purity.clean("kg", "x", "Mono ke kwenda na marché.")[0] == "Mono ke kwenda na zandu."
    assert purity.invented("kg", "Nge ke zola kusumba nki na zandu ?") == []
    assert purity.invented("kg", "Nge ke zola kublabika ?") == ["kublabika"]
    assert for_lang("kg").correct("mono ke kwenda na zandu")["fixes"] == []
    with TestClient(app) as c:
        r = c.post("/api/converse", json={"lang": "kg", "message": "comment dit-on maison en kikongo ?"}).json()
        assert r["reply"] == "Nzo", r
        assert c.post("/api/converse", json={"lang": "kg", "message": "mbote"}).json()["method"] == "base"


def test_kikongo_readings():
    """Lectures à voix haute : accord, contrôle du son, confidentialité, suppression, reprise par l'entraînement."""
    import io
    import math
    import wave
    from array import array
    from app.config import DATA_DIR, LECTURES_DIR
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import train_voice

    def wav(seconds=2.0, level=0.3, rate=48000):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(array("h", (int(32767 * max(-1, min(1, level * math.sin(i / 20))))
                                      for i in range(int(seconds * rate)))).tobytes())
        return buf.getvalue()

    with TestClient(app) as c:
        a, b = _user(c, "lecteur_a"), _user(c, "lecteur_b")
        assert c.get("/api/lectures/next").status_code == 401
        assert c.get("/api/lectures/next?lang=fr", headers=a).status_code == 400
        first = c.get("/api/lectures/next", headers=a).json()
        assert first["progress"]["count"] == 0 and len(first["sentences"]) == 5
        s1, s2, s3 = first["sentences"][:3]

        def send(s, data, who=a, **form):
            return c.post("/api/lectures", headers=who, files={"audio": ("x.wav", data, "audio/wav")},
                          data={"lang": "kg", "key": s["key"], "consent": "true", **form})
        assert send(s1, wav(), consent="false").status_code == 400
        for broken in (wav(0.3), wav(13), wav(level=0.01), wav(level=3), wav(rate=8000), b"pas un son"):
            assert send(s1, broken).status_code == 422
        assert list(LECTURES_DIR.iterdir()) == []             # rien n'est gardé d'un refus
        r = send(s1, wav(), voice_consent="true")
        assert r.status_code == 200 and r.json()["progress"] == {"count": 1, "seconds": 2.0}, r.text
        assert send(s1, wav()).status_code == 409 and len(list(LECTURES_DIR.iterdir())) == 1
        assert send(s2, wav()).status_code == 200              # sans accord pour la voix de synthèse
        assert c.post("/api/lectures/flag", headers=a, data={"lang": "kg", "key": s3["key"]}).status_code == 200
        left = {s["key"] for s in c.get("/api/lectures/next", headers=a).json()["sentences"]}
        assert not left & {s1["key"], s2["key"], s3["key"]}
        assert len(c.get("/api/lectures/mine", headers=a).json()) == 2
        rid = r.json()["id"]
        # gardé en FLAC : même son, échantillon par échantillon, mais plus petit
        import soundfile as sf
        kept = c.get(f"/api/lectures/{rid}/audio", headers=a).content
        assert kept[:4] == b"fLaC" and len(kept) < len(wav()) / 2
        assert (sf.read(io.BytesIO(kept), dtype="int16")[0] == sf.read(io.BytesIO(wav()), dtype="int16")[0]).all()
        assert send(s1, kept, who=b).status_code == 200 and send(s2, kept[:len(kept) // 2], who=b).status_code == 422
        assert c.get(f"/api/lectures/{rid}/audio", headers=b).status_code == 404
        assert c.delete(f"/api/lectures/{rid}", headers=b).status_code == 404
        # l'entraînement de la voix ne prend que les phrases autorisées pour cela
        files = train_voice.lectures_of("kikongo-lecteur_a", DATA_DIR / "okapiai.db")
        assert [t for _, t in files] == [s1["text"]] and files[0][0].exists()
        assert train_voice.lectures_of("kikongo-lecteur_b") == []
        assert c.delete(f"/api/lectures/{rid}", headers=a).json()["progress"]["count"] == 1
        assert len(list(LECTURES_DIR.iterdir())) == 2
        for page in ("/connexion", "/inscription"):
            assert 'id="form"' in c.get(page).text
        assert "Prêtez votre voix" in c.get("/enregistrer.html").text


def test_learning_games():
    """Quiz rapide et jeu de mémoire : toutes les langues, même sans phrase validée."""
    with TestClient(app) as c:
        for lang in ("ln", "sw", "kg", "lua"):
            themes = c.get(f"/api/learn/themes?lang={lang}").json()
            assert themes and all(t["count"] >= 4 for t in themes), (lang, themes)
            q = c.get(f"/api/learn/quick-quiz?lang={lang}&n=10").json()["questions"]
            assert len(q) == 10 and {x["kind"] for x in q} == {"traduire", "sens", "ecoute"}
            for x in q:
                assert x["answer"] in x["choices"] and len(set(x["choices"])) == 4, x
                assert x["tts_url"].startswith(f"/api/tts?lang={lang}&")
            m = c.get(f"/api/learn/memory?lang={lang}&pairs=6&theme={themes[0]['theme']}").json()["pairs"]
            assert len(m) == 6 and len({p["word"] for p in m}) == 6 and len({p["fr"] for p in m}) == 6
            cards = c.get(f"/api/learn/cards?lang={lang}&limit=5").json()
            assert len(cards) == 5
        r = c.get("/api/learn/quick-quiz?lang=ln&theme=Nombres").json()["questions"]
        assert all(x["theme"] == "Nombres" for x in r)
        assert c.get("/api/learn/quick-quiz?lang=fr").status_code == 400
        assert c.get("/api/learn/memory?lang=ln&theme=inexistant").status_code == 404


if __name__ == "__main__":
    test_kikongo()
    test_kikongo_readings()
    test_course_review()
    test_style_examples_by_language()
    test_no_invented_words()
    test_no_language_mix()
    test_current_lexicon()
    test_course_lessons()
    test_learning_games()
    test_gpu_released_during_training()
    test_phrase_translation_and_voices()
    test_learner_hearing()
    test_free_ai_relay()
    test_full_flow()
    test_voice_contribution_and_audio_access()
    test_conversation_dialogue_and_ai()
    test_word_meaning()
    test_voice_live_conversation()
    test_dataset_recordings()
    print("OK")
