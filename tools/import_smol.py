"""Lingala, tshiluba et swahili : mots et phrases traduits par des professionnels (google/smol, CC BY 4.0).

  python tools/import_kikongo.py telecharger && python tools/import_kikongo.py traduire   # français des phrases
  python tools/import_smol.py                  # écrit dataset/sources/smol/{mots_ln,mots_lua,phrases_ln,phrases_sw}.jsonl

Les phrases anglaises sont les mêmes pour toutes les langues : le français traduit pour le kikongo resert ici.
Les sens français viennent d'une traduction automatique de l'anglais : « needs_review ».
"""
import json
import sys
import urllib.request

import import_kikongo as kikongo

OUT = kikongo.ROOT / "dataset" / "sources" / "smol"
RAW = OUT / "brut"
URL = "https://huggingface.co/datasets/google/smol/resolve/main/{0}/en_{1}.jsonl"
# (jeu, langue, fichier écrit)
SETS = (("gatitos", "ln", "mots_ln"), ("gatitos", "lua", "mots_lua"),
        ("smolsent", "ln", "phrases_ln"), ("smolsent", "sw", "phrases_sw"))


def main() -> None:
    from app.services.lexicon import key
    RAW.mkdir(parents=True, exist_ok=True)
    for name, lang, target in SETS:
        path = RAW / f"{name}_en_{lang}.jsonl"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(name, lang), path)
        english = kikongo.rows(kikongo.RAW / f"{name}_en_ktu.jsonl")
        if not english:
            raise SystemExit("Lancer d'abord tools/import_kikongo.py telecharger puis traduire.")
        # dernière ligne gagnante : les phrases retraduites corrigent les premières
        french = {english[r["i"]]["src"]: r["fr"] for r in kikongo.rows(kikongo.RAW / f"{name}_fr.jsonl")}
        out, seen = [], set()
        for r in kikongo.rows(path):
            fr = french.get(r["src"])
            for nat in (r["trgs"] if "trgs" in r else [r["trg"]]) if fr else []:
                nat = " ".join(nat.split())
                k = (key(nat), key(fr))
                if all(k) and k not in seen and not (name == "smolsent" and k[0] == k[1]):
                    seen.add(k)
                    out.append({"fr": fr, lang: nat, "source": name, "needs_review": True})
        (OUT / f"{target}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                             encoding="utf-8", newline="\n")
        print(f"{target} : {len(out)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
