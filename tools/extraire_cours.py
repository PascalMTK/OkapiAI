"""Cours audio corrigés (dataset/knowledge/cours_corriges.tsv) -> phrases traduites utilisées par OkapiAI.

  python tools/extraire_cours.py

Le fichier .tsv s'édite à la main : « @<id du cours> », puis « clip|français|langue nationale ». Après une
correction, relancer cet outil. Il écrit :
  dataset/knowledge/phrases_cours_ln.jsonl       lingala, lu par backend/app/services/parallels.py
  dataset/sources/tshiluba/cours_lua.jsonl       tshiluba, lu par backend/app/services/vocab_lua.py
  dataset/knowledge/tetela_cours.jsonl           tetela : gardé pour plus tard, pas une langue du site
et remplit les textes des clips concernés. Un clip validé par un locuteur (tools/review_server.py) l'emporte sur le
.tsv et n'est jamais modifié ; un clip qu'il a rejeté retire la phrase. Les autres clips gardent « needs_review » : ces textes viennent d'une
reconnaissance automatique corrigée par une IA, sans locuteur natif : ils ne servent pas à entraîner les voix.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TSV = ROOT / "dataset" / "knowledge" / "cours_corriges.tsv"
CLIPS = ROOT / "dataset" / "clips"
OUT = {"ln": ROOT / "dataset" / "knowledge" / "phrases_cours_ln.jsonl",
       "lua": ROOT / "dataset" / "sources" / "tshiluba" / "cours_lua.jsonl",
       "tll": ROOT / "dataset" / "knowledge" / "tetela_cours.jsonl"}
FIELD = {"ln": "lingala", "lua": "tshiluba", "tll": "tetela"}


def read_pairs(text: str) -> list[dict]:
    """[{"cours", "lang", "clip", "fr", "nat"}] ; une ligne mal formée arrête tout, avec son numéro."""
    rows, course = [], None
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            course = line[1:]
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3 or not parts[1] or not parts[2] or not course or (parts[0] and not parts[0].isdigit()):
            raise ValueError(f"ligne {n} mal formée : {line}")
        rows.append({"cours": course, "lang": course.split("-")[1], "clip": int(parts[0] or 0),
                     "fr": parts[1], "nat": parts[2]})
    return rows


def load_clips(course: str) -> list[dict]:
    text = (CLIPS / course / "metadata.jsonl").read_text(encoding="utf-8")
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def apply_reviews(rows: list[dict], clips: dict[str, list[dict]]) -> list[dict]:
    """Phrases finales : la version du locuteur quand le clip est validé, sans celles qu'il a rejetées."""
    out = []
    for r in rows:
        if r["clip"] > len(clips[r["cours"]]):
            raise ValueError(f"{r['cours']} : le clip {r['clip']} n'existe pas ({len(clips[r['cours']])} clips)")
        c = clips[r["cours"]][r["clip"] - 1] if r["clip"] else None
        if c is None or c.get("needs_review", True):
            out.append({**r, "needs_review": True})
        elif c["lang"] not in ("rejet", "fr"):
            nat = c.get(FIELD[r["lang"]]) or r["nat"]
            out.append({**r, "fr": c.get("francais") or r["fr"], "nat": nat, "needs_review": False})
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def main() -> None:
    pairs = read_pairs(TSV.read_text(encoding="utf-8"))
    clips = {c: load_clips(c) for c in dict.fromkeys(r["cours"] for r in pairs)}
    rows = apply_reviews(pairs, clips)
    for lang, path in OUT.items():
        seen, out = set(), []
        for r in (r for r in rows if r["lang"] == lang):
            if (r["fr"].lower(), r["nat"].lower()) in seen:
                continue
            seen.add((r["fr"].lower(), r["nat"].lower()))
            out.append({"fr": r["fr"], lang: r["nat"], "source": r["cours"], "clip": r["clip"] or None,
                        "needs_review": r["needs_review"]})
        write(path, out)
        print(f"{path.relative_to(ROOT)} : {len(out)} phrases, dont {sum(not r['needs_review'] for r in out)} relues")
    for course, items in clips.items():
        field = FIELD[course.split("-")[1]]
        for c in items:                        # repart de zéro : un clip retiré du .tsv redevient vide
            if c.get("needs_review", True):
                c["francais"] = c[field] = ""
        for r in pairs:
            if r["cours"] == course and r["clip"] and items[r["clip"] - 1].get("needs_review", True):
                items[r["clip"] - 1].update({"francais": r["fr"], field: r["nat"]})
        write(CLIPS / course / "metadata.jsonl", items)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
