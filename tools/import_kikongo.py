"""Kikongo ya leta (kituba) : mots et phrases traduits en français, depuis deux sources libres.

  python tools/import_kikongo.py telecharger      # sources -> dataset/sources/kikongo/brut/
  python tools/import_kikongo.py traduire         # anglais -> français par Gemini (reprend où il s'est arrêté)
  python tools/import_kikongo.py construire       # écrit mots.jsonl et phrases.jsonl

Sources :
  google/smol (CC BY 4.0)   GATITOS (4 000 mots) et SmolSent (863 phrases), traduits par des professionnels
  FSI « Kituba Basic Course », L. Swift et E. Zola, 1963, publié par le gouvernement américain (Archive.org)
Le français vient d'une traduction automatique de l'anglais : « needs_review ». Une phrase extraite du cours
numérisé n'est gardée que si ses mots figurent vraiment dans la page (l'IA ne peut rien y ajouter).
Le cours note l'usage oral de l'ouest (mu, betu, bau, maza) : il est ramené à la norme du kikongo ya leta
(mono, beto, bo, masa) ; la forme d'origine reste dans « kg_oral », pour que le site comprenne les deux.
SmolDoc n'est pas utilisé : il est écrit en munukutuba de Brazzaville (munu, yawu), pas en kikongo ya leta.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "dataset" / "sources" / "kikongo"
RAW = OUT / "brut"
SMOL = "https://huggingface.co/datasets/google/smol/resolve/main/{0}/en_ktu.jsonl"
FSI = "https://archive.org/download/micro_IA41153618_0037/micro_IA41153618_0037_djvu.txt"
MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest")

# usage oral de l'ouest (cours FSI) -> norme kikongo ya leta (SmolSent, GATITOS)
ORAL = {"mu": "mono", "munu": "mono", "betu": "beto", "benu": "beno", "bau": "bo", "yau": "yo", "vwanda": "vanda",
        "kuvwanda": "kuvanda", "vwandaka": "vandaka", "kuvwandaka": "kuvandaka", "mpe": "mpi", "kasi": "kansi",
        "maza": "masa", "melesi": "mersi", "ikele": "kele", "samu": "sambu", "zona": "zola", "zonaka": "zolaka", "kuzona": "kuzola", "bambote": "mbote"}

ASK_FR = ("Traduis de l'anglais vers le français courant. Chaque ligne donne un numéro, l'anglais, et son équivalent en "
          "kikongo pour lever les ambiguïtés (« you » = tu si « nge », vous si « beno »). Pour un mot seul, donne le mot du "
          "dictionnaire (verbe à l'infinitif, sans article). Réponds uniquement en JSON : {\"1\": \"…\", \"2\": \"…\"}.")
ASK_FSI = ("Voici un extrait numérisé (reconnaissance de texte imparfaite, colonnes mélangées) d'un cours de kituba (kikongo ya "
           "leta) en anglais. Relève toutes les paires « phrase ou mot en kituba / sens anglais » dont tu es certain, dialogues "
           "surtout. Recopie le kituba tel qu'il est écrit, en recollant les mots coupés et en retirant les marques de "
           "découpage (ku-bik-a -> kubika, m,.basi -> mbasi) ; n'ajoute aucun mot. Ignore les explications de grammaire, les "
           "mots français et les paires douteuses. Traduis le sens en français courant. Réponds uniquement en JSON : "
           "[{\"kg\": \"…\", \"fr\": \"…\"}]. Liste vide s'il n'y en a pas.")


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def telecharger() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in (("gatitos_en_ktu.jsonl", SMOL.format("gatitos")), ("smolsent_en_ktu.jsonl", SMOL.format("smolsent")),
                      ("fsi.txt", FSI)):
        if not (RAW / name).exists():
            urllib.request.urlretrieve(url, RAW / name)
        print(name, (RAW / name).stat().st_size, "octets")


def ask(system: str, text: str):
    """Réponse JSON de Gemini ; patiente quand l'offre gratuite est saturée."""
    import os

    import app.config  # noqa: F401  (charge les clés de backend/.env)
    for attempt in range(40):
        model = MODELS[attempt % len(MODELS)]
        body = {"system_instruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": text}]}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 16000, "responseMimeType": "application/json"}}
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", json.dumps(body).encode(),
            {"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                parts = json.load(r)["candidates"][0]["content"]["parts"]
            return json.loads("".join(p.get("text", "") for p in parts))
        except Exception as exc:  # noqa: BLE001  (saturation, JSON coupé : on réessaie avec un autre modèle)
            print("  ", model, str(exc)[:80], flush=True)
            time.sleep(5 + 5 * (attempt // len(MODELS)))
    raise SystemExit("Gemini ne répond plus : relancer plus tard, le travail fait est conservé.")


def save(cache: Path, item: dict) -> None:
    with cache.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def traduire(pause: float) -> None:
    for name, size in (("smolsent", 40), ("gatitos", 100)):
        src, cache = rows(RAW / f"{name}_en_ktu.jsonl"), RAW / f"{name}_fr.jsonl"
        # l'IA recopie parfois le kikongo au lieu de traduire : ces phrases sont redemandées, sans lui
        copied = lambda i, fr: name == "smolsent" and _letters(fr)[:25] == _letters(src[i]["trg"])[:25]  # noqa: E731
        done = {r["i"] for r in rows(cache) if not copied(r["i"], r["fr"])}
        hints = not rows(cache)
        todo = [i for i in range(len(src)) if i not in done]
        for b in range(0, len(todo), size):
            ids = todo[b:b + size]
            kg = lambda r: r.get("trg") or " / ".join(r["trgs"])  # noqa: E731
            ans = ask(ASK_FR, "\n".join(f"{i}. {src[i]['src']}" + (f"  [{kg(src[i])}]" if hints else "") for i in ids))
            for i in ids:
                if isinstance(ans, dict) and str(ans.get(str(i)) or "").strip() and not copied(i, str(ans[str(i)])):
                    save(cache, {"i": i, "fr": str(ans[str(i)]).strip()})
            print(name, b + len(ids), "/", len(todo), flush=True)
            time.sleep(pause)
    text = (RAW / "fsi.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    cache, size, overlap = RAW / "fsi_fr.jsonl", 260, 20
    done = {r["i"] for r in rows(cache)}
    for i in range(1400, len(text), size - overlap):
        if i in done:
            continue
        ans = ask(ASK_FSI, "\n".join(x for x in text[i:i + size] if x.strip()))
        pairs = [p for p in ans if isinstance(p, dict) and p.get("kg") and p.get("fr")] if isinstance(ans, list) else []
        save(cache, {"i": i, "paires": pairs})
        print("fsi", i, "/", len(text), len(pairs), flush=True)
        time.sleep(pause)


def _letters(s: str) -> str:
    from app.services.lexicon import key
    return re.sub(r"[^a-z]", "", key(s))


def norme(kg: str) -> str:
    def word(m):
        new = ORAL.get(m.group(0).lower())
        return m.group(0) if not new else new[:1].upper() + new[1:] if m.group(0)[0].isupper() else new
    return re.sub(r"[^\W\d_]+", word, kg)


def construire() -> None:
    from app.services.lexicon import key
    words, sentences, seen = [], [], set()

    def add(kg: str, fr: str, source: str):
        kg, fr = " ".join(kg.split()).strip(" ;,"), " ".join(fr.split()).strip(" ;,")
        kg = re.sub(r"\s*\([^)]*\)", "", kg)
        kg = re.sub(r"(?<!\w)['’]|['’](?!\w)", "", kg)        # apostrophes isolées laissées par la numérisation
        oral, kg = kg, norme(kg) if source == "fsi" else kg
        k = (key(kg), key(fr))
        if not all(k) or k in seen or k[0] == k[1]:
            return
        seen.add(k)
        row = {"kg": kg, "fr": fr, "source": source, "needs_review": True}
        if oral != kg:
            row["kg_oral"] = oral
        (sentences if len(kg.split()) >= 4 or (len(kg.split()) >= 2 and kg[-1] in ".?!") else words).append(row)

    src, fr = rows(RAW / "gatitos_en_ktu.jsonl"), {r["i"]: r["fr"] for r in rows(RAW / "gatitos_fr.jsonl")}
    for i, r in enumerate(src):
        for w in r["trgs"] if i in fr else []:
            add(w, fr[i], "gatitos")
    lines = (RAW / "fsi.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    kept = dropped = 0
    for chunk in rows(RAW / "fsi_fr.jsonl"):
        page = _letters(" ".join(lines[chunk["i"]:chunk["i"] + 260]))
        for p in chunk["paires"]:
            ok = all(_letters(w) in page for w in str(p["kg"]).split())
            kept, dropped = kept + ok, dropped + (not ok)
            if ok:
                add(str(p["kg"]), str(p["fr"]), "fsi")
    src, fr = rows(RAW / "smolsent_en_ktu.jsonl"), {r["i"]: r["fr"] for r in rows(RAW / "smolsent_fr.jsonl")}
    for i, r in enumerate(src):
        if i in fr:
            add(r["trg"], fr[i], "smolsent")
    for name, data in (("mots", words), ("phrases", sentences)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data),
                                           encoding="utf-8", newline="\n")
    print(f"{len(words)} mots, {len(sentences)} phrases ; cours FSI : {kept} paires gardées, {dropped} écartées (absentes de la page)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["telecharger", "traduire", "construire"])
    ap.add_argument("--pause", type=float, default=4.0)
    a = ap.parse_args()
    {"telecharger": telecharger, "traduire": lambda: traduire(a.pause), "construire": construire}[a.action]()
