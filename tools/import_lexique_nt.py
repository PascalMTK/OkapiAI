"""Lexique français ↔ tshiluba du Nouveau Testament (Les frères chrétiens, POCC, RDC, 2021).

  python tools/import_lexique_nt.py --web <page.html> --pdf <Lexique_francais_Tshiluba_...pdf>

  --web : https://www.biblafrique.net/Tshiluba/Lexique_Tshiluba_Renvois_vers_FR.htm (tshiluba -> français)
  --pdf : le livre (français/tshiluba, deux colonnes) ; demande `pdftohtml` (Poppler) dans le PATH
          ou --pdftohtml <chemin>. Les entrées sont en gras, les définitions en maigre.

Sorties dans dataset/sources/tshiluba/ (livre sous © : usage personnel, non versionné) :
  lexique_nt.jsonl     {"lua": [formes], "fr": [sens], "source"}
  paralleles.jsonl     {"fr", "lua", "entree", "source"}   définitions traduites, sens par sens
"""
import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "sources" / "tshiluba"
SOURCE = "Lexique du Nouveau Testament français/tshiluba, 2021"
COLUMN_X = 330          # milieu de page : à gauche le français, à droite le tshiluba

# « (Matt. 18.3; Act. 3.19) », « (1 Kol. 7.22) » : renvois bibliques
_REF = re.compile(r"\(\s*(?:voir\s+)?(?:[1-3]\s*)?[A-ZÉÈ][A-Za-zÀ-ÿ]{0,8}\.?\s*\d[^)]*\)?")
_PAREN = re.compile(r"\([^)]*\)?")


def clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).replace("\xad", "").replace("\xa0", " ").replace("’", "'")
    return " ".join(text.split())


def forms(text: str) -> list[str]:
    """« Kusua, kunanga 1. » -> ["Kusua", "kunanga"] : formes séparées, sans précisions entre parenthèses."""
    text = re.sub(r"\b\d+\.?\s*$", "", _PAREN.sub(" ", clean(text)))
    out = []
    for w in re.split(r"[,;/]|\s+-\s+|\s–\s", text):
        w = " ".join(w.split()).strip(" .:-…")
        if len(w) > 1 and not re.search(r"\d", w) and w.lower() not in (x.lower() for x in out):
            out.append(w)
    return out


# ---------- page web ----------
def read_web(path: str) -> list[tuple[str, str]]:
    rows = []
    for tr in re.findall(r"<tr.*?</tr>", Path(path).read_text(encoding="utf-8"), re.S):
        cells = [clean(td) for td in re.findall(r"<td.*?</td>", tr, re.S)]
        if len(cells) == 2 and all(cells):
            rows.append((cells[1], cells[0]))      # (français, tshiluba)
    return rows


# ---------- PDF ----------
def read_pdf(path: str, tool: str) -> list[dict]:
    """[{"fr": (mot, définition), "lua": (mot, définition)}] : une rangée du tableau à deux colonnes."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([tool, "-xml", "-i", "-hidden", "-enc", "UTF-8", path, f"{tmp}/lex"],
                       check=True, capture_output=True)
        xml = Path(tmp, "lex.xml").read_text(encoding="utf-8")
    rows: list[dict] = []
    side = None
    for page in re.findall(r'<page number="(\d+)".*?>(.*?)</page>', xml, re.S):
        if int(page[0]) < 7:
            continue                                # titre, préface, abréviations
        for left, body in re.findall(r'<text top="\d+" left="(\d+)"[^>]*>(.*?)</text>', page[1], re.S):
            text = clean(body)
            if not text or re.fullmatch(r"\d+|[A-Z]", text):
                continue                            # numéro de page, lettre de section
            col = "fr" if int(left) < COLUMN_X else "lua"
            bold = "<b>" in body
            if col == "fr" and side != "fr" and bold:
                rows.append({"fr": [], "lua": []})
            elif col == "fr" and bold and rows and rows[-1]["fr"] and not rows[-1]["fr"][-1][0]:
                rows.append({"fr": [], "lua": []})  # deux entrées françaises qui se suivent
            side = col
            if rows:
                rows[-1][col].append((bold, text))
    out = []
    for r in rows:
        cell = {}
        for col in ("fr", "lua"):
            head, i = [], 0
            while i < len(r[col]) and r[col][i][0]:
                head.append(r[col][i][1])
                i += 1
            cell[col] = (" ".join(head), " ".join(t for _, t in r[col][i:]))
        out.append(cell)
    return out


def senses(text: str) -> list[str]:
    """Définition découpée en sens numérotés (« 1. … 2. … »), sans renvois bibliques."""
    text = _REF.sub(" ", text)
    parts = re.split(r"(?:^|\s)\d\.\s*(?=[A-ZÉÈÀÂÎÔ])", " " + text)
    return [" ".join(p.split()).strip(" ;,.") for p in parts if len(p.split()) >= 1 and p.strip(" ;,.")]


def parallels(cell: dict) -> list[tuple[str, str]]:
    """Phrases parallèles d'une rangée : même nombre de sens des deux côtés, longueurs comparables."""
    f, l = senses(cell["fr"][1]), senses(cell["lua"][1])
    if len(f) != len(l):
        return []
    out = []
    for a, b in zip(f, l):
        # même nombre de phrases : on les apparie une à une (plus précis), sinon le sens entier
        sa, sb = (re.split(r"(?<=[.!?:])\s+(?=[A-ZÉÈÀ])", x) for x in (a, b))
        pairs = list(zip(sa, sb)) if len(sa) == len(sb) else [(a, b)]
        for x, y in pairs:
            x, y = x.strip(" .;:,"), y.strip(" .;:,")
            nx, ny = len(x.split()), len(y.split())
            if nx >= 3 and ny >= 2 and 0.4 <= len(y) / len(x) <= 2.5 and nx <= 45 and x.lower() != y.lower():
                out.append((x, y))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web")
    ap.add_argument("--pdf")
    ap.add_argument("--pdftohtml", default=shutil.which("pdftohtml") or "pdftohtml")
    a = ap.parse_args()
    entries, par = [], []
    for fr, lua in (read_web(a.web) if a.web else []):
        entries.append((forms(fr), forms(lua)))
    n_web = len(entries)
    for cell in (read_pdf(a.pdf, a.pdftohtml) if a.pdf else []):
        fr, lua = forms(cell["fr"][0]), forms(cell["lua"][0])
        if fr and lua and max(len(x.split()) for x in fr + lua) <= 6:
            entries.append((fr, lua))
        par += [(x, y, cell["fr"][0]) for x, y in parallels(cell)]
    seen, kept = set(), []
    for fr, lua in entries:
        k = (tuple(x.lower() for x in fr), tuple(x.lower() for x in lua))
        if fr and lua and k not in seen:
            seen.add(k)
            kept.append({"lua": lua, "fr": fr, "source": SOURCE})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lexique_nt.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    uniq = {(x.lower(), y.lower()): {"fr": x, "lua": y, "entree": clean(e), "source": SOURCE} for x, y, e in par}
    (OUT / "paralleles.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in uniq.values()), encoding="utf-8")
    print(f"{len(kept)} entrées ({n_web} de la page web) ; {len(uniq)} phrases parallèles -> {OUT}")


if __name__ == "__main__":
    main()
