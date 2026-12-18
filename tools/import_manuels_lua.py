"""Manuels scolaires congolais en tshiluba -> phrases de tous les jours.

  python tools/import_manuels_lua.py --guide <2_Guide-Tshiluba.pdf> --crs <Manuel-de-lapprenant-Ciluba-CRS-N2.pdf>

  --guide : guide du maître, 2e année (ministère de l'Enseignement primaire, 2019) : histoires,
            questions et réponses, définitions, consignes de classe ; deux colonnes mêlées de français
  --crs   : manuel de l'apprenant, Ciluba niveau 2 (ministère des Affaires sociales, 2018)
Demande `pdftohtml` (Poppler) dans le PATH ou --pdftohtml <chemin>.

Sorties dans dataset/sources/tshiluba/ (manuels sans licence indiquée : usage personnel, non versionné) :
  phrases_ecole.jsonl   {"text", "type": recit|question|definition|consigne, "reponse"?, "source"}
  pluriels.jsonl        {"singulier", "pluriel", "source"}   « budimi » ku bumue … « madimi » ku bungi
"""
import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "sources" / "tshiluba"
sys.path.insert(0, str(ROOT / "backend"))
from app.services.lexicon import key  # noqa: E402

GUIDE = "Guide du maître tshiluba, 2e année primaire, RDC, 2019"
CRS = "Manuel de l'apprenant ciluba, CRS niveau 2, RDC, 2018"
FRENCH = set("""le la les des du un une est et dans avec sur pour par que qui les leur ses son sa cette ce ces aux
au en ou il elle on ne pas plus texte lecture leçon lecon page élèves eleves mots lettre lettres syllabes phrase
phrases thème theme objectifs manuel guide maître enseignant faire lire écrire tableau réponses libres sujet
matériel évaluation evaluation étude activités activites durée min unité unite dire puis chaque image affiche
demander voir même démarche suivre celle domicile devoir vocabulaire compréhension reconnaissance""".split())


def clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return text.replace("\xad", "").replace("\xa0", " ").replace("’", "'").replace("\ufffd", "").replace("\uf0b7", "")


def pages(path: str, tool: str) -> list[list[tuple[int, int, str, str]]]:
    """Par page : [(gauche, droite, brut, texte)] dans l'ordre du PDF."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([tool, "-xml", "-i", "-hidden", "-enc", "UTF-8", path, f"{tmp}/doc"],
                       check=True, capture_output=True)
        xml = Path(tmp, "doc.xml").read_text(encoding="utf-8")
    out = []
    for body in re.findall(r'<page number="\d+".*?>(.*?)</page>', xml, re.S):
        out.append([(int(x), int(x) + int(w), raw, clean(raw)) for x, w, raw in
                    re.findall(r'<text top="-?\d+" left="(-?\d+)" width="(-?\d+)"[^>]*>(.*?)</text>', body, re.S)])
    return out


def lines(page) -> list[str]:
    """Lignes reconstituées : un morceau qui commence là où finit le précédent le prolonge (« tsh » + « ibasa »)."""
    out, end = [], None
    for left, right, raw, text in page:
        if "<i>" in raw or not text.strip() and not out:
            mark = True                              # consignes au maître (italique, en français)
        else:
            mark = False
        if end is not None and abs(left - end) <= 2 and out:
            out[-1] += text
        else:
            out.append(text)
        if mark:
            out[-1] += "\x00"
        end = right
    return out


_BREAK = re.compile(r"^\s*(?:M\s*:|[A-Z]\.\s|[a-z]\.\s|\d+\.\s|➢|•|–\s|-\s|Cil?ejil|Cilejel|Note\s*:|Devoir|UNITE|LEÇON|Thème|"
                    r"Sous-thème|Sujet|Objectifs|Matériel|Références|Je fais|Nous faisons|Tu fais|Congo_lot|Mukanda wa mulong)")


def blocks(page) -> list[tuple[str, str]]:
    """[(genre, texte)] : « M : … » = parole du maître, le reste = récit."""
    out: list[list[str]] = []
    for line in lines(page):
        if "\x00" in line:
            out.append(["stop", ""])
            continue
        t = " ".join(line.split())
        # en-têtes, numéros de page et titres de semaine du manuel
        if not t or re.search(r"Mukanda wa mulong\w+ kalasa|Congo_lot|^Lumingu lua \d+|^[\d\s•]+$|^Nd?i (?:njoja|mbala)\b", t):
            out.append(["stop", ""])
            continue
        if _BREAK.match(t) or not out or out[-1][0] == "stop":
            kind = "maitre" if re.match(r"M\s*:", t) else "recit"
            out.append([kind, re.sub(r"^(?:M\s*:|[a-zA-Z\d]+\.\s|•|➢|-|–|Cilejilu\s*:|Cilejelu\s*:)\s*", "", t)])
        else:
            out[-1][1] += " " + t
    return [(k, t) for k, t in out if t]


class Tshiluba:
    """Reconnaît une phrase tshiluba : mots connus (corpus existant) et pas de français."""
    def __init__(self):
        freq: Counter = Counter()
        for line in (OUT / "phrases.jsonl").read_text(encoding="utf-8").splitlines():
            freq.update(key(json.loads(line)["text"]).split())
        self.words = {w for w, n in freq.items() if n >= 2}

    def ok(self, text: str, minimum: int = 3) -> bool:
        toks = [w for w in key(text).split() if w.isalpha()]
        if len(toks) < minimum or len(toks) > 40:
            return False
        if re.match(r"(?:nd|nde)?i? ?(?:Ndi ngamba|Mpindiewu,? ndi|Nyi mvu|Exemple)", text):
            return False                             # consignes répétées à chaque leçon, exercices
        if any(t in FRENCH for t in toks) or re.search(r"[éèêàùâîôçœ…]|_{2}|\.{4}|\d\.\d", text):
            return False
        if sum(len(t) == 1 for t in toks) > 1:       # exercices de lettres : « a A b B »
            return False
        # ciluba officiel : « c » pour « tsh » ; on compare les deux graphies
        caps = [w for w in text.split() if w[:1].isalpha()]
        if len(caps) >= 3 and sum(w[0].isupper() for w in caps) / len(caps) > 0.6:
            return False                             # liste de mots, pas une phrase
        known = sum(1 for t in toks if t in self.words or t.replace("c", "tsh") in self.words
                    or t.replace("tsh", "c") in self.words)
        return known / len(toks) >= 0.5


# (--) marque dans le guide une affirmation FAUSSE que l'élève doit refuser
_PLURAL = re.compile(r"«\s*([\w' -]{4,}?)\s*»\s*ku bumue.{0,25}?«\s*([\w' -]{4,}?)\s*»\s*ku bungi(?!\s*\.?\s*\(--)", re.I)


def sentences(text: str) -> list[tuple[str, str]]:
    """[(phrase, réponse)] ; la réponse est la parenthèse qui suit une question du maître."""
    out = []
    for m in re.finditer(r"([^.!?()]+[.!?]*[\"”»]?)\s*(?:\(([^)]*)\))?", text):
        s = " ".join(m.group(1).split()).strip(" ,;:-“”\"«»")
        if s:
            a = " ".join((m.group(2) or "").split()).strip(" .")
            out.append((s, a))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide")
    ap.add_argument("--crs")
    ap.add_argument("--pdftohtml", default=shutil.which("pdftohtml") or "pdftohtml")
    a = ap.parse_args()
    lua, rows, plur = Tshiluba(), {}, {}
    for path, source, first in ((a.guide, GUIDE, 14), (a.crs, CRS, 6)):
        if not path:
            continue
        for page in pages(path, a.pdftohtml)[first:]:
            for kind, block in blocks(page):
                for sg, pl in _PLURAL.findall(block):
                    if len(sg.strip()) > 3:
                        plur[(sg.strip().lower(), pl.strip().lower())] = source
                if "ku bumue" in block or "ku bungi" in block:
                    continue                          # exercices de grammaire
                for s, answer in sentences(block):
                    if answer.startswith("-") or not lua.ok(s):   # « (--) » : affirmation fausse
                        continue
                    if s.endswith("?"):
                        typ = "question"
                    elif kind == "maitre":
                        typ = "definition" if re.match(r"\w{4,} (?:mm|mb|nd[aiu]n|ntsh|nc)\w+ ", s) else "consigne"
                    else:
                        typ = "recit"
                    r = rows.setdefault(key(s), {"text": s[0].upper() + s[1:], "type": typ, "source": source, "n": 0})
                    r["n"] += 1
                    if typ == "question" and answer and "ponses" not in answer and len(answer) < 80 \
                            and not re.search(r"^[-\d ]*$|page|élève|[A-Z]{2}|\bmin\b", answer) \
                            and len(answer) > 2:
                        r["reponse"] = answer
    (OUT / "phrases_ecole.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
    (OUT / "pluriels.jsonl").write_text(
        "".join(json.dumps({"singulier": s, "pluriel": p, "source": src}, ensure_ascii=False) + "\n"
                for (s, p), src in plur.items()), encoding="utf-8")
    print(f"{len(rows)} phrases {dict(Counter(r['type'] for r in rows.values()))}, "
          f"{sum('reponse' in r for r in rows.values())} réponses, {len(plur)} pluriels -> {OUT}")


if __name__ == "__main__":
    main()
