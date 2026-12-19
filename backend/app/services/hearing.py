"""Écoute tolérante : comprendre un apprenant même s'il prononce mal.

La reconnaissance vocale écrit ce qu'elle entend ; un débutant dit souvent « mbote » comme
« bote », « malamu » comme « maramou », « kinshasa » comme « kinchasa »… Ici, chaque mot
inconnu est rapproché du mot lingala connu le plus proche, en ignorant les différences
typiques d'un apprenant, puis la phrase entière est rapprochée d'une phrase courante.

Vocabulaire : dictionnaire (lexicon), phrases du corpus LRSC (lues par des natifs) et
échanges de base ; un mot fréquent dans le corpus l'emporte sur un mot rare.
"""
import json
import logging
import re
import threading
from collections import Counter
from difflib import SequenceMatcher, get_close_matches
from typing import Optional

from ..config import DATASET_DIR
from .lexicon import COMMON_FR, key, lexicon

log = logging.getLogger("okapiai.hearing")

LRSC = DATASET_DIR / "sources" / "lrsc" / "metadata.jsonl"
# Phrases tshiluba (textes publics + transcriptions d'enregistrements), voir tools/import_tshiluba.py
TSHILUBA = DATASET_DIR / "sources" / "tshiluba" / "phrases.jsonl"
TSHILUBA_ECOLE = DATASET_DIR / "sources" / "tshiluba" / "phrases_ecole.jsonl"   # tools/import_manuels_lua.py
# Kikongo ya leta : tools/import_kikongo.py
KIKONGO = [DATASET_DIR / "sources" / "kikongo" / f for f in ("mots.jsonl", "phrases.jsonl")]
PHRASE_CUTOFF = 0.82   # ressemblance minimale pour reconnaître une phrase courante entière


def soft(text: str, lang: str = "ln") -> str:
    """Forme « d'oreille » : ce qu'un apprenant confond devient identique."""
    t = key(text)
    if lang == "lua":
        # tshiluba = ciluba : « tsh » et « c » notent le même son ; l devient d devant i (dina/lina)
        t = t.replace("tsh", "c").replace("ch", "c")
        t = re.sub(r"l(?=i)", "d", t)
    t = t.replace("ou", "u").replace("sh", "s").replace("qu", "k").replace("q", "k")
    if lang != "lua":
        t = t.replace("ch", "s")
        t = re.sub(r"c(?=[aou])", "k", t)
    t = t.replace("r", "l").replace("y", "i").replace("w", "u")
    t = re.sub(r"gu(?=[ie])", "g", t)             # « mingui », « mingwi » = mingi
    t = re.sub(r"[mn](?=[bdgkpstvzfj])", "", t)   # mb, nd, ng, nz, nk… : la nasale s'entend peu
    t = re.sub(r"(.)\1+", r"\1", t)                # lettres doublées
    return t


# Préfixes sujet/temps et terminaisons des verbes : « nakolia », « tolei », « alingaki »
_PREFIXES = sorted({p + t for p in ("na", "o", "a", "to", "bo", "ba", "e", "mo", "li", "ma", "bi", "")
                    for t in ("ko", "zo", "")} - {""}, key=len, reverse=True)
_SUFFIXES = ("aki", "ake", "aka", "ki", "i", "a", "e", "")


class Hearing:
    def __init__(self, lang: str = "ln"):
        self.lang = lang
        self._lock = threading.Lock()
        self._freq: Optional[Counter] = None        # mot -> fréquence
        self._by_soft: dict[str, str] = {}          # forme d'oreille -> mot le plus fréquent
        self._phrases: list[tuple[str, str]] = []   # (forme d'oreille, phrase courante)
        self._french: set[str] = set()              # mots français : on les laisse tels quels
        self._voice_french: Optional[set[str]] = None   # mots français à réécrire pour la voix

    def _load(self) -> None:
        with self._lock:
            if self._freq is not None:
                return
            from .basics import BASICS
            freq: Counter = Counter()
            corpora = [(LRSC, "lingala", 1)] if self.lang == "ln" else \
                [(p, "kg", 1) for p in KIKONGO] if self.lang == "kg" else \
                [(TSHILUBA, "text", 1), (TSHILUBA_ECOLE, "text", 3)]    # langue courante : compte plus que la Bible
            for corpus, field, weight in corpora:
                if not corpus.exists():
                    continue
                for line in corpus.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        freq.update({w: weight * n for w, n in
                                     Counter(key(json.loads(line).get(field, "")).split()).items()})
            freq["okapiai"] += 100   # le nom du bot, dans toutes les langues
            phrases = []
            for triggers, reply, _ in BASICS.get(self.lang, []):
                for t in triggers:
                    freq.update({w: 50 for w in key(t).split()})   # mots de tous les jours
                    if len(t.split()) >= 2:
                        phrases.append((self._soft(t), key(t)))
                freq.update({w: 20 for w in key(reply).split()})
            lexicon._load()
            if self.lang == "ln":
                for k in lexicon._ln:
                    if " " not in k and k.isalpha():
                        freq[k] += 1
            # Le lingala parlé mélange du français (« malade », « université ») : ces mots-là
            # ne sont pas des fautes de prononciation.
            from .lexicon import COMMON_FR
            french = {w for k in list(lexicon._fr) + list(COMMON_FR) for w in key(k).split() if len(w) > 2}
            by_soft: dict[str, str] = {}
            for w, _ in freq.most_common():             # le plus fréquent gagne
                by_soft.setdefault(self._soft(w), w)
            self._freq, self._by_soft, self._phrases, self._french = freq, by_soft, phrases, french - set(freq)
            log.info("Écoute tolérante (%s) : %d mots, %d phrases courantes", self.lang, len(freq), len(phrases))

    def _soft(self, text: str) -> str:
        return soft(text, self.lang)

    def is_french(self, word: str) -> bool:
        """Pour la voix : mot français glissé dans la langue (« université », « voiture »). Les emprunts
        présents dans le corpus comptent aussi (la voix ne sait pas les lire tels quels), mais pas les
        vrais mots de la langue (dictionnaire lingala, échanges de base)."""
        self._load()
        k = key(word)
        if self._voice_french is None:
            french = {w for f in list(lexicon._fr) + list(COMMON_FR) for w in key(f).split() if len(w) > 2}
            national = {w for k2 in lexicon._ln for w in k2.split()} if self.lang == "ln" else set(self._freq)
            from .basics import BASICS
            for triggers, reply, _ in BASICS.get(self.lang, []):
                national.update(w for t in triggers for w in key(t).split())
                national.update(key(reply).split())
            self._voice_french = french - national
        return k in self._voice_french

    def _known_verb(self, w: str) -> bool:
        """Forme conjuguée d'un verbe connu (ko + racine dans le vocabulaire ou le dictionnaire).
        Lingala seulement : en tshiluba, le corpus (27 000 phrases) contient déjà les formes conjuguées."""
        if self.lang != "ln":
            return False
        for p in _PREFIXES:
            if not w.startswith(p) or len(w) - len(p) < 2:
                continue
            rest = w[len(p):]
            # même forme avec un autre sujet (« olei » connu -> « tolei », « nalei »)
            if len(rest) >= 3 and any(q + rest in self._freq for q in ("na", "o", "a", "to", "bo", "ba", "e")):
                return True
            for suf in _SUFFIXES:
                if suf and not rest.endswith(suf):
                    continue
                stem = rest[:len(rest) - len(suf)] if suf else rest
                if len(stem) < 2:
                    continue
                for v in ("ko" + stem + "a", "ko" + stem, "ko" + stem + "e"):
                    if v in self._freq or (len(v) > 3 and lexicon.lookup(v, fuzzy=False)[1]):
                        return True
        return False

    def _known(self, w: str) -> bool:
        return len(w) < 2 or w in self._freq or w in self._french or not w.isalpha() or self._known_verb(w)

    def _word(self, w: str) -> str:
        if self._known(w):
            return w
        s = self._soft(w)
        if s in self._by_soft:
            return self._by_soft[s]
        if len(s) < 4:              # trop court pour deviner sans risque
            return w
        # Tshiluba : vocabulaire immense (Bible) où chaque mot a un voisin proche ; on ne
        # rapproche donc que vers des mots courants, et de plus près.
        strict = self.lang != "ln"
        pool = [k for k in self._by_soft if abs(len(k) - len(s)) <= 2
                and (not strict or self._freq[self._by_soft[k]] >= 5)]
        close = get_close_matches(s, pool, n=5, cutoff=(0.86 if strict else 0.8) if len(s) >= 6
                                  else (0.9 if strict else 0.84))
        if not close:
            return w
        # même début de mot d'abord (on entend surtout mal le milieu et la fin), puis la
        # ressemblance, puis la fréquence
        best = max(close, key=lambda c: (c[0] == s[0], round(SequenceMatcher(None, s, c).ratio(), 2),
                                         self._freq[self._by_soft[c]]))
        if best[0] != s[0]:
            return w
        return self._by_soft[best]

    def _split(self, w: str) -> Optional[list[str]]:
        """« kesosa » -> ["ke", "sosa"] : mots collés par la reconnaissance (kikongo, où les petits mots
        ke, me, na, ya se disent d'un souffle avec le suivant). None si le découpage n'est pas sûr."""
        def parts(s, depth):
            if self._freq[s] >= 3:
                yield [s]
            if depth:
                for i in range(2, len(s) - 1):
                    if self._freq[s[:i]] >= 20:              # seul un mot très courant se détache devant
                        for rest in parts(s[i:], depth - 1):
                            yield [s[:i], *rest]
        found = [p for p in parts(w, 2) if len(p) > 1]
        return max(found, key=lambda p: (-len(p), min(self._freq[x] for x in p))) if found else None

    def _resegment(self, words: list[str]) -> list[str]:
        """Recolle (« bake to » -> bakento) puis redécoupe (« bikabeto » -> bika beto) les mots inconnus."""
        out, i = [], 0
        while i < len(words):
            w = words[i]
            if i + 1 < len(words) and (self._freq[w] < 3 or self._freq[words[i + 1]] < 3):
                joined = self._by_soft.get(self._soft(w + words[i + 1]))
                if joined and len(joined) >= 5 and self._freq[joined] >= 3:
                    out.append(joined)
                    i += 2
                    continue
            out += (self._split(w) or [w]) if self._freq[w] < 3 and len(w) >= 4 else [w]
            i += 1
        return out

    def correct(self, text: str) -> dict:
        """{"text": phrase comprise, "heard": phrase entendue, "fixes": [[entendu, compris], …]}"""
        self._load()
        heard = (text or "").strip()
        words = key(heard).split()
        if self.lang == "kg":
            words = self._resegment(words)
        out, i = [], 0
        while i < len(words):
            w = words[i]
            # mot coupé en deux par la reconnaissance (« nazo lia » -> « nazolia ») : seulement
            # si l'un des morceaux n'existe pas seul
            if i + 1 < len(words) and (w + words[i + 1]) in self._freq and \
                    (w not in self._freq or words[i + 1] not in self._freq):
                out.append(w + words[i + 1])
                i += 2
                continue
            out.append(self._word(w))
            i += 1
        fixed = " ".join(out)
        # phrase courante entière (salutations, questions de base), seulement s'il reste un mot
        # incompris : une phrase faite de mots connus garde son sens (« tolei » ≠ « olei »)
        s = self._soft(fixed) if not all(self._known(w) for w in out) else ""
        best, score = None, 0.0
        for ps, phrase in self._phrases:
            if abs(len(ps) - len(s)) <= max(3, len(ps) // 3):
                r = SequenceMatcher(None, s, ps).ratio()
                if r > score:
                    best, score = phrase, r
        if best and score >= PHRASE_CUTOFF and best != fixed:
            fixed = best
        fixes = [[a, b] for a, b in zip(key(heard).split(), fixed.split()) if a != b] \
            if len(fixed.split()) == len(words) else ([[key(heard), fixed]] if fixed != key(heard) else [])
        return {"text": fixed if fixed != key(heard) else heard, "heard": heard, "fixes": fixes}


hearing = Hearing("ln")
_BY_LANG = {"ln": hearing, "lua": Hearing("lua"), "kg": Hearing("kg")}


def for_lang(lang: str) -> Optional[Hearing]:
    """L'écoute tolérante d'une langue, si on a son vocabulaire."""
    return _BY_LANG.get(lang)
