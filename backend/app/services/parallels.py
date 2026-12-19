"""Phrases parallèles français ↔ langue nationale : recherche des plus proches d'un message.

Sans modèle : les mots rares communs comptent le plus (IDF), dans l'une ou l'autre langue. Les phrases
trouvées sont envoyées à l'IA comme exemples traduits ; une phrase identique sert de réponse directe.

Lingala : dataset/knowledge/phrases_cours_ln.jsonl, tiré des cours audio (tools/extraire_cours.py).
Tshiluba : voir vocab_lua.py.
"""
import json
import logging
import math
import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

from ..config import DATASET_DIR
from .frenchforms import candidates
from .lexicon import key

log = logging.getLogger("okapiai.parallels")

FR_STOP = set("""je tu il elle on nous vous ils elles me te lui leur moi toi soi le la les un une des du de au aux et
ou a est suis es sont sommes etes ai as ont avez avons ce cet cette ces ca cela que qui quoi dans en sur pour par
avec ne pas plus mon ma mes ton ta tes son sa ses votre vos notre nos leurs y se si mais donc car tres""".split())


def read_jsonl(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [json.loads(x) for x in lines if x.strip()]


def french_words(text: str) -> list[str]:
    """« J'ai acheté du pain » -> ["achete", "pain"] (clés, sans mots outils ni élisions)."""
    return [w for w in re.sub(r"\b(?:qu|[a-z])'", " ", key(text)).split() if w not in FR_STOP and len(w) > 2]


def _short(_text: str, pair: dict) -> bool:
    """Une longue phrase de presse aide peu et encombre l'IA."""
    return len(pair["fr"].split()) <= 22


class Parallels:
    """`pairs` : [{"fr", "nat", "label"}]. `nat_key` : clé de comparaison de la langue nationale."""

    def __init__(self, pairs: list[dict], nat_key: Callable[[str], str] = key, nat_stop: frozenset = frozenset(),
                 known_french: Optional[set] = None, accept: Optional[Callable[[str, dict], bool]] = None):
        self.pairs, self.nat_key, self.nat_stop, self.accept = pairs, nat_key, nat_stop, accept
        # formes françaises connues : « achetons » et « acheter » doivent tomber sur la même entrée
        self._forms = known_french or {w for p in pairs for w in french_words(p["fr"])}
        index: dict[str, list[int]] = defaultdict(list)
        self._exact: dict[str, int] = {}
        for i, p in enumerate(pairs):
            for t in self._terms(p["fr"], p["nat"]):
                index[t].append(i)
            self._exact.setdefault(self._exact_key(p["fr"]), i)
        n = max(1, len(pairs))
        self._index = dict(index)
        self._idf = {t: math.log(1 + n / len(ids)) for t, ids in index.items()}

    @staticmethod
    def _exact_key(french: str) -> str:
        return " ".join(key(french).replace("-", " ").split())

    def _terms(self, french: str, nat: str) -> set[str]:
        fr = {next((c for c in reversed(candidates(w)) if c in self._forms), w) for w in french_words(french)}
        return fr | {"=" + t for t in self.nat_key(nat).split() if t not in self.nat_stop and len(t) > 1}

    def exact(self, french: str) -> Optional[dict]:
        """La paire dont le français est exactement `french` (ponctuation et accents ignorés)."""
        i = self._exact.get(self._exact_key(french))
        return self.pairs[i] if i is not None else None

    def search(self, text: str, limit: int = 4, floor: float = 6.0) -> list[dict]:
        scores: dict[int, float] = defaultdict(float)
        for t in self._terms(text, text) & self._index.keys():
            for i in self._index[t]:
                scores[i] += self._idf[t]
        ok = [i for i, s in scores.items() if s >= floor and (not self.accept or self.accept(text, self.pairs[i]))]
        ok.sort(key=lambda i: (-scores[i] / (4 + len(self.pairs[i]["fr"].split())) ** 0.5, i))
        return [self.pairs[i] for i in ok[:limit]]

    def examples_for_ai(self, text: str, limit: int = 4, floor: float = 6.0) -> list[dict]:
        return [{"texte": p["nat"], "sens": f"{p['fr']} ({p['label']})"} for p in self.search(text, limit, floor)]


SMOL = DATASET_DIR / "sources" / "smol"                      # tools/import_smol.py


class LingalaLessons:
    """Phrases traduites de lingala (cours audio, SmolSent), chargées à la première demande."""
    PATH = DATASET_DIR / "knowledge" / "phrases_cours_ln.jsonl"
    # mots outils, et surtout « te » : négation en lingala, pronom en français (« je veux te voir »)
    STOP = frozenset("te na ya yo ye pe mpe po ba ke nga ngai".split())

    def __init__(self):
        self._lock = threading.Lock()
        self._par: Optional[Parallels] = None

    def get(self) -> Parallels:
        with self._lock:
            if self._par is None:
                self._par = Parallels([{"fr": r["fr"], "nat": r["ln"], "label": "cours de lingala"}
                                       for r in read_jsonl(self.PATH)] +
                                      [{"fr": r["fr"], "nat": r["ln"], "label": "phrase traduite"}
                                       for r in read_jsonl(SMOL / "phrases_ln.jsonl")], nat_stop=self.STOP, accept=_short)
                log.info("Lingala : %d phrases traduites", len(self._par.pairs))
            return self._par


class SwahiliSentences:
    """Phrases traduites de swahili (SmolSent)."""
    STOP = frozenset("na ya wa za la kwa ni cha vya katika hii hiyo huo je si".split())

    def __init__(self):
        self._lock = threading.Lock()
        self._par: Optional[Parallels] = None

    def get(self) -> Parallels:
        with self._lock:
            if self._par is None:
                self._par = Parallels([{"fr": r["fr"], "nat": r["sw"], "label": "phrase traduite"}
                                       for r in read_jsonl(SMOL / "phrases_sw.jsonl")], nat_stop=self.STOP, accept=_short)
            return self._par


lessons_ln = LingalaLessons()
sentences_sw = SwahiliSentences()
