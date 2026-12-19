"""Mesure la traduction français -> tshiluba / lingala / kikongo / swahili de l'IA sur des phrases mises de côté.

  python tools/eval_traduction.py choisir --lang lua --n 60        # tire le jeu de test (une fois)
  python tools/eval_traduction.py mesurer --lang lua --nom apres   # traduit et note
  python tools/eval_traduction.py mesurer --lang lua --nom avant --code <autre dossier backend>

Les phrases du test sont retirées du vocabulaire de l'IA avant la mesure (sinon elle recopierait la
réponse). Une phrase restée sans réponse (quota épuisé) n'est jamais notée : relancer la même commande
reprend où la mesure s'était arrêtée. Note : chrF (0 à 100, ressemblance avec la traduction de référence, lettres par groupes de 1 à 6),
adaptée aux langues à préfixes. Jeux de test et résultats : backend/data/eval/ (non versionné).
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "backend" / "data" / "eval"
PAIRS = {"lua": (ROOT / "dataset/sources/tshiluba/paralleles.jsonl", "lua"),
         "ln": (ROOT / "dataset/knowledge/phrases_cours_ln.jsonl", "ln"),
         "sw": (ROOT / "dataset/sources/smol/phrases_sw.jsonl", "sw"),
         "kg": (ROOT / "dataset/sources/kikongo/phrases.jsonl", "kg")}


def chrf(hyp: str, ref: str, beta: float = 2.0, order: int = 6) -> float:
    def norm(s):
        s = re.sub(r"[^\w\s]", "", s.lower()).replace("tsh", "c")
        return "".join(s.split())
    h, r, scores = norm(hyp), norm(ref), []
    for n in range(1, order + 1):
        a = Counter(h[i:i + n] for i in range(len(h) - n + 1))
        b = Counter(r[i:i + n] for i in range(len(r) - n + 1))
        if not a or not b:
            continue
        same = sum((a & b).values())
        p, q = same / sum(a.values()), same / sum(b.values())
        scores.append((1 + beta ** 2) * p * q / (beta ** 2 * p + q) if p + q else 0.0)
    return 100 * sum(scores) / len(scores) if scores else 0.0


def choisir(lang: str, n: int) -> None:
    path, field = PAIRS[lang]
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    if lang == "lua":
        sys.path.insert(0, str(ROOT / "backend"))
        from app.services.lexicon import key
        from app.services.vocab_lua import _RELIGION
        rows = [r for r in rows if 4 <= len(r["fr"].split()) <= 12 and not _RELIGION.search(key(r["fr"] + " " + r["lua"]))]
    elif lang in ("kg", "sw"):
        rows = [r for r in rows if 4 <= len(r["fr"].split()) <= 12 and len(r[lang].split()) >= 3]
    else:
        rows = [r for r in rows if len(r["fr"].split()) >= 2]
    random.Random(2026).shuffle(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"test_{lang}.json").write_text(json.dumps(
        [{"fr": r["fr"], "ref": r[field]} for r in rows[:n]], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{min(n, len(rows))} phrases de test sur {len(rows)}")


def mesurer(lang: str, nom: str, code: str, pause: float) -> None:
    sys.path.insert(0, code)
    os.environ.setdefault("OKAPI_ENV_FILE", str(ROOT / "backend" / ".env"))
    os.environ["OKAPI_LLM_TIMEOUT"] = "40"
    test = json.loads((EVAL / f"test_{lang}.json").read_text(encoding="utf-8"))
    hidden = {t["fr"] for t in test}
    import app.config  # noqa: F401  (charge les clés)
    try:                                   # retire les réponses du test des données de l'IA
        from app.services import parallels, vocab_lua
        read = parallels.read_jsonl

        def without_test(path):
            return [r for r in read(path) if not (isinstance(r.get("fr"), str) and r["fr"] in hidden)]
        parallels.read_jsonl = vocab_lua.read_jsonl = without_test
        from app.services import vocab_kg
        vocab_kg.read_jsonl = without_test
    except ImportError:
        pass                               # ancien code : il ne connaît pas ces phrases
    from app.services import conversation, llm
    from app.services.translator import translate  # noqa: F401
    conversation.translator.translate = lambda db, text, src, tgt: {"method": None, "translation": None}
    import logging
    logging.basicConfig(level=logging.ERROR)
    path = EVAL / f"{lang}_{nom}.json"
    done = {}
    if path.exists():                      # reprise : on garde les phrases déjà traduites
        done = {o["fr"]: o for o in json.loads(path.read_text(encoding="utf-8"))["phrases"] if o["hyp"]}

    def save():
        mean = sum(o["chrf"] for o in out) / len(out) if out else 0.0
        path.write_text(json.dumps({"chrf": mean, "complet": len(out) == len(test), "phrases": out},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        return mean

    out = []
    for i, t in enumerate(test):
        if t["fr"] in done:
            out.append(done[t["fr"]])
            continue
        for attempt in range(15):
            r = conversation.answer_phrase(None, lang, t["fr"])
            if r["method"] == "ia":
                break
            llm.ai_chat._paused.clear()
            time.sleep(6)
        hyp = r["reply"] or ""
        if not hyp:
            out += [done[x["fr"]] for x in test[i + 1:] if x["fr"] in done]
            save()
            sys.exit(f"== {lang} {nom} : INCOMPLET, {len(out)}/{len(test)} phrases. L'IA ne répond plus "
                     "(quota ?) : relancez la même commande plus tard.")
        out.append({**t, "hyp": hyp, "chrf": round(chrf(hyp, t["ref"]), 1), "ia": llm.ai_chat.last_provider})
        print(f"{i + 1:3} {out[-1]['chrf']:5} {t['fr']} | {hyp} | réf. {t['ref']}", flush=True)
        time.sleep(pause)
    mean = save()
    print(f"== {lang} {nom} : chrF {mean:.1f} sur {len(out)} phrases, services {dict(Counter(o['ia'] for o in out))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["choisir", "mesurer"])
    ap.add_argument("--lang", choices=list(PAIRS), default="lua")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--nom", default="essai")
    ap.add_argument("--code", default=str(ROOT / "backend"))
    ap.add_argument("--pause", type=float, default=4.0)
    a = ap.parse_args()
    choisir(a.lang, a.n) if a.action == "choisir" else mesurer(a.lang, a.nom, a.code, a.pause)
