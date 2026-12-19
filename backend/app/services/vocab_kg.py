"""Vocabulaire kikongo ya leta (kituba) ↔ français : ancrage de l'IA et réponses directes.

Données : dataset/sources/kikongo/{mots,phrases}.jsonl (tools/import_kikongo.py) : lexique GATITOS et phrases
SmolSent (Google, CC BY 4.0), dialogues du cours FSI. Fichiers absents : ignorés.

Le verbe ne se conjugue presque pas : « ke sala » (fait), « salaka » (faisait), « me sala » (a fait),
« ta sala » (fera). On retrouve donc kusala en ôtant -aka et en rendant le ku-.
"""
import logging
import re
import threading
from typing import Optional

from ..config import DATASET_DIR
from .frenchforms import candidates
from .lexicon import key
from .parallels import Parallels, read_jsonl

log = logging.getLogger("okapiai.vocab_kg")

SOURCES = DATASET_DIR / "sources" / "kikongo"
LABELS = {"gatitos": "lexique kikongo", "fsi": "cours de kikongo", "smolsent": "phrase traduite"}
# Usages courants qui passent devant le lexique (formes présentes dans le cours FSI et dans GATITOS)
COMMON = {
    "bonjour": ["mbote"], "salut": ["mbote"], "merci": ["matondo"], "merci beaucoup": ["matondo mingi"],
    "oui": ["ee"], "non": ["ve"], "manger": ["kudia"], "boire": ["kunwa"], "dormir": ["kulala"], "aller": ["kwenda"],
    "venir": ["kwiza"], "parler": ["kutuba"], "faire": ["kusala"], "travailler": ["kusala"], "travail": ["kisalu"],
    "voir": ["kutala"], "vouloir": ["kuzola"], "aimer": ["kuzola"], "savoir": ["kuzaba"], "acheter": ["kusumba"],
    "maison": ["nzo"], "eau": ["masa"], "nourriture": ["madia"], "argent": ["mbongo"], "marché": ["zandu"],
    "enfant": ["mwana"], "enfants": ["bana"], "homme": ["bakala"], "femme": ["nkento"], "village": ["bwala"],
    "mais": ["kansi"], "bien": ["mbote"], "beaucoup": ["mingi"], "demain": ["mbasi"],
}
_ARTICLE = re.compile(r"^(?:le|la|les|l'|un|une|des|du|de la|de l'|se|s')\s*(?=\w)")
_STOP = set("""je tu il elle on nous vous ils elles me te lui leur moi toi le la les un une des du de au aux et ou a
est suis es sont ai as ont avez avons ce cet cette ces que qui quoi dans en sur pour par avec ne pas plus mon ma mes
ton ta tes son sa ses votre vos notre nos leurs y se si mais donc car tres
mono mu nge yandi beto betu beno bo bau yo ke kele me ta na ya ti mpe mpi ve to""".split())


def _fr_key(text: str) -> str:
    return _ARTICLE.sub("", key(text)).strip()


class VocabKg:
    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False
        self._fr: dict[str, list[str]] = {}
        self._kg: dict[str, list[str]] = {}
        self._shown: dict[str, str] = {}
        self._label: dict[str, str] = {}
        self.forms: set[str] = set()                  # tous les mots vus, phrases comprises
        self._parallels = Parallels([])

    def _load(self):
        with self._lock:
            if self._loaded:
                return
            for fr, words in COMMON.items():
                for w in words:
                    self._add(fr, w, "usage courant")
            pairs = []
            for r in read_jsonl(SOURCES / "mots.jsonl"):
                label = LABELS.get(r["source"], r["source"])
                self._add(r["fr"], r["kg"], label)
                self.forms.update(key(r["kg"] + " " + r.get("kg_oral", "")).split())
                if len(r["kg"].split()) >= 2:
                    pairs.append({"fr": r["fr"], "nat": r["kg"], "label": label})
            for r in read_jsonl(SOURCES / "phrases.jsonl"):
                self.forms.update(key(r["kg"] + " " + r.get("kg_oral", "")).split())
                pairs.append({"fr": r["fr"], "nat": r["kg"], "label": LABELS.get(r["source"], r["source"])})
            self._parallels = Parallels(pairs, nat_stop=frozenset(_STOP),
                                        accept=lambda _t, p: len(p["fr"].split()) <= 22)
            self._loaded = True
            log.info("Vocabulaire kikongo : %d entrées françaises, %d mots, %d phrases", len(self._fr), len(self._kg), len(pairs))

    def _add(self, fr: str, kg: str, label: str):
        fk, kk = _fr_key(fr), key(kg)
        if not fk or not kk:
            return
        words = self._fr.setdefault(fk, [])
        if kk not in (key(w) for w in words):
            words.append(kg[:1].lower() + kg[1:])
        senses = self._kg.setdefault(kk, [])
        if fk not in (_fr_key(s) for s in senses):
            senses.append(fr.lower())
        self._label.setdefault(kk, label)
        self._shown.setdefault(kk, kg[:1].lower() + kg[1:])

    def size(self) -> tuple[int, int]:
        self._load()
        return len(self._kg), len(self._parallels.pairs)

    def reverse(self, fr: str) -> list[str]:
        """Mots kikongo pour un mot ou une expression en français (formes fléchies comprises)."""
        self._load()
        k = _fr_key(fr)
        if k in self._fr:
            return self._fr[k]
        return [] if " " in k else next((self._fr[c] for c in candidates(k) if c in self._fr), [])

    def exact(self, french: str) -> Optional[dict]:
        self._load()
        return self._parallels.exact(french)

    def lemma(self, word: str) -> Optional[str]:
        """Clé du dictionnaire : « salaka » -> kusala, « bamuntu » -> muntu, ou None."""
        self._load()
        k = key(word)
        stems = [k]
        if k.endswith("aka") and len(k) > 4:
            stems.append(k[:-2])
        for s in stems:
            for c in (s, "ku" + s, "kw" + s[1:] if s.startswith("u") else "", s[2:] if s.startswith("ba") and len(s) > 4 else "",
                      s[2:] if s.startswith("ku") and len(s) > 4 else ""):
                if c and c in self._kg:
                    return c
        return None

    def knows(self, word: str) -> bool:
        """Mot attesté (lexique, cours, phrases) ou forme d'un verbe attesté."""
        self._load()
        k = key(word)
        stem = k[:-2] if k.endswith("aka") and len(k) > 4 else k
        stem = stem[2:] if stem.startswith("ku") and len(stem) > 4 else stem
        return (k in self.forms or self.lemma(k) is not None or stem in self.forms or "ku" + stem in self.forms
                or stem + "ka" in self.forms or (k.startswith("ba") and k[2:] in self.forms))

    def describe(self, kg: str) -> Optional[dict]:
        self._load()
        k = key(kg) if " " in kg.strip() else self.lemma(kg)
        if not k or k not in self._kg:
            return None
        return {"word": self._shown[k], "pos": None, "sens": ", ".join(self._kg[k][:4]),
                "note": None if k == key(kg) else f"forme de « {self._shown[k]} »", "source": self._label[k]}

    def examples_for(self, text: str, limit: int = 14, sentences: int = 6) -> list[dict]:
        """Ancrage de l'IA : mots du message (français ou kikongo), puis phrases traduites proches."""
        self._load()
        words = re.sub(r"\b[a-z]{1,2}'", " ", key(text)).split()
        out, used = [], set()
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                g = " ".join(words[i:i + n])
                if used & set(range(i, i + n)) or (n == 1 and (len(g) < 3 or g in _STOP)):
                    continue
                french = self.reverse(g)
                k = None if french else (self.lemma(g) if n == 1 else g)
                if french:
                    out.append({"texte": " / ".join(french[:3]), "sens": f"{g} ({self._label.get(key(french[0]), 'lexique kikongo')})"})
                elif k in self._kg:
                    note = "" if k == g else f", de « {self._shown[k]} »"
                    out.append({"texte": g, "sens": f"{' / '.join(self._kg[k][:3])}{note} ({self._label[k]})"})
                else:
                    continue
                used |= set(range(i, i + n))
        return out[:limit] + self._parallels.examples_for_ai(text, sentences, floor=5.0)


vocab_kg = VocabKg()
