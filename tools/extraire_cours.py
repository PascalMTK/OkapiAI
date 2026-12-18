"""Cours audio corrigés (dataset/knowledge/cours_corriges.tsv) -> phrases traduites utilisées par OkapiAI.

  python tools/extraire_cours.py

Le fichier .tsv s'édite à la main : « @<id du cours> », puis « clip|français|langue nationale ». Après une
correction, relancer cet outil. Il écrit :
  dataset/knowledge/phrases_cours_ln.jsonl       lingala, lu par backend/app/services/parallels.py
  dataset/sources/tshiluba/cours_lua.jsonl       tshiluba, lu par backend/app/services/vocab_lua.py
  dataset/knowledge/tetela_cours.jsonl           tetela : gardé pour plus tard, pas une langue du site
et remplit les textes des clips concernés. Les clips gardent « needs_review » : ces textes viennent d'une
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


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def main() -> None:
    rows = read_pairs(TSV.read_text(encoding="utf-8"))
    for lang, path in OUT.items():
        seen, out = set(), []
        for r in (r for r in rows if r["lang"] == lang):
            if (r["fr"].lower(), r["nat"].lower()) in seen:
                continue
            seen.add((r["fr"].lower(), r["nat"].lower()))
            out.append({"fr": r["fr"], lang: r["nat"], "source": r["cours"], "clip": r["clip"] or None,
                        "needs_review": True})
        write(path, out)
        print(f"{path.relative_to(ROOT)} : {len(out)} phrases")
    for course in dict.fromkeys(r["cours"] for r in rows):
        meta = CLIPS / course / "metadata.jsonl"
        clips = [json.loads(x) for x in meta.read_text(encoding="utf-8").splitlines() if x.strip()]
        for c in clips:                        # repart de zéro : un clip retiré du .tsv redevient vide
            c["francais"] = c[FIELD[c["lang"]]] = ""
        for r in (r for r in rows if r["cours"] == course and r["clip"]):
            if r["clip"] > len(clips):
                raise ValueError(f"{course} : le clip {r['clip']} n'existe pas ({len(clips)} clips)")
            clips[r["clip"] - 1].update({"francais": r["fr"], FIELD[r["lang"]]: r["nat"]})
        write(meta, clips)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
