"""Vocabulaire tshiluba ↔ français : ancrage de l'IA et réponses directes (« comment dit-on X ? »).

Sources de dataset/sources/tshiluba/, de la plus courante à la plus biblique :
  vocab_fr.jsonl     glossaire du blog « Des mots et des langues » (tools/import_eklablog_lua.py)
  cours_lua.jsonl    mots et phrases des cours audio (tools/extraire_cours.py)
  ../smol/mots_lua.jsonl  lexique courant GATITOS, Google (tools/import_smol.py)
  lexique_nt.jsonl   lexique français/tshiluba du Nouveau Testament (tools/import_lexique_nt.py)
  paralleles.jsonl   définitions traduites du même livre : phrases parallèles
Les fichiers absents sont ignorés.

Les mots du message sont cherchés aussi sous leur forme de base : « mangeons » -> manger -> kudia,
« badia » -> kudia -> manger. « c » et « tsh » notent le même son et sont confondus.
"""
import logging
import re
import threading

from ..config import DATASET_DIR
from .frenchforms import candidates
from .lexicon import key
from .parallels import Parallels, read_jsonl

log = logging.getLogger("okapiai.vocab_lua")

SOURCES = DATASET_DIR / "sources" / "tshiluba"
# (fichier, étiquette montrée à l'IA, rang : 0 = usage courant)
WORDS = (("vocab_fr.jsonl", "glossaire tshiluba", 0),
         ("cours_lua.jsonl", "cours de tshiluba", 0),
         ("../smol/mots_lua.jsonl", "lexique courant", 0),
         ("lexique_nt.jsonl", "lexique tshiluba", 1))
_ARTICLE = re.compile(r"^(?:le|la|les|l'|un|une|des|du|de la|de l'|se|s')\s*(?=\w)")

# Usages courants qui passent devant les dictionnaires : mots déjà présents dans les expressions
# vérifiées du site (llm.PHRASEBOOK, basics.BASICS), dans les manuels scolaires ou dans le lexique
COMMON = {
    "bonjour": ["moyo"], "salut": ["moyo"], "bonsoir": ["moyo"], "merci": ["tuasakidila"],
    "merci beaucoup": ["tuasakidila bikole"], "oui": ["eyowa"], "non": ["tòo"], "au revoir": ["shala bimpe"],
    "bien": ["bimpe"], "beaucoup": ["bikole", "bungi"], "maintenant": ["mpindiewu", "katataka"],
    "aujourd'hui": ["lelu"], "maison": ["nzubu"], "ecole": ["kalasa"], "marche": ["tshisalu"],
    "manger": ["kudia"], "boire": ["kunua"], "aller": ["kuya"], "venir": ["kulua"], "vouloir": ["kusua"],
    "aimer": ["kusua", "kunanga"], "avoir": ["kuikala ne"], "etre": ["kuikala"], "travailler": ["kuenza mudimu"],
    "dormir": ["kulala"], "comprendre": ["kumvua"], "entendre": ["kumvua"], "parler": ["kuakula"],
    "peur": ["buowa"], "pluie": ["mvula"], "jouer": ["kunaya"], "enfants": ["bana"], "poisson": ["mushipa"], "poissons": ["mishipa"],
    "dire": ["kuamba"], "faire": ["kuenza"], "voir": ["kumona"], "acheter": ["kusumba"], "lire": ["kubala"],
    "ecrire": ["kufunda"], "apprendre": ["kulonga"], "savoir": ["kumanya"], "argent": ["makuta"],
    "nourriture": ["biakudia"], "hopital": ["lupitadi"], "livre": ["mukanda"], "enseignant": ["mulongeshi"],
    "professeur": ["mulongeshi"], "eleve": ["mulongi"], "travail": ["mudimu"], "ami": ["mulunda"],
    "enfant": ["muana"], "pere": ["tatu"], "mere": ["mamu"], "homme": ["mulume"], "femme": ["mukaji"],
}
# mots outils : les expliquer un par un encombre l'IA sans l'aider
_STOP = set("""je tu il elle on nous vous ils elles me te lui leur moi toi le la les un une des du de au aux et ou a
est suis es sont ai as ont avez avons ce cet cette ces que qui quoi dans en sur pour par avec ne pas plus mon ma mes
ton ta tes son sa ses votre vos notre nos leurs y se si mais donc car tres
ne mu ku pa bua wa ba ya bia tshia cia ka tua kua mua udi badi bidi idi tshidi ndi tudi nudi kadi to anyi ewu eu
""".split())
# marques du sujet et du temps devant un radical verbal : ba-dia, u-ya, n-enda, tu-vua
_SUBJECT = re.compile(r"^(?:ne|nga|ka)?(?:ci|ba|bi|bu|ku|lu|ma|mi|mu|nu|tu|di|n|m|u|i|a)?(?:aka|a|ka|kadi|vua)?")


# Le lexique vient du Nouveau Testament : ses phrases religieuses ne servent que si le message l'est aussi
_RELIGION = re.compile(r"\b(?:dieu|jesus|christ|seigneur|esprit|bible|biblique|croyants?|chretiens?|apotres?|ange?s?|"
                       r"peches?|eglise|israel|juifs?|pere celeste|foi|evangile|paul|pierre|ciel|cieux|royaume|prophet\w*|"
                       r"sacrifi\w*|temple|sainte?s?|ame|satan|diable|resurrection|prier|priere|nzambi|yesu|kilisto|yehowa)\b")
_NAMES = {"kalala", "kabedi", "kalanga", "milolo", "mulamba", "kalubi", "tshibola", "cibola", "kasonga", "kananga",
          "kabongo", "ntumba", "mbuyi", "kanku", "kazadi", "ngalula", "kapinga", "tshikapa", "cikapa", "okapiai"}


def lua_key(text: str) -> str:
    """Clé de comparaison tshiluba : sans tons, « tsh » = « c » (tshiluba / ciluba)."""
    return key(text).replace("tsh", "c")


def _fr_key(text: str) -> str:
    return _ARTICLE.sub("", key(text)).strip()


def _same_register(message: str, pair: dict) -> bool:
    """Écarte les phrases longues, et les phrases religieuses si le message ne l'est pas."""
    return len(pair["fr"].split()) <= 16 and (
        bool(_RELIGION.search(key(message))) or not _RELIGION.search(key(pair["fr"] + " " + pair["nat"])))


class VocabLua:
    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False
        self._fr: dict[str, list[str]] = {}                 # « coeur » -> ["muoyo"]
        self._lua: dict[str, list[str]] = {}                # « muoyo » -> ["coeur"]
        self._label: dict[str, str] = {}                    # clé tshiluba -> source
        self._shown: dict[str, str] = {}                    # clé tshiluba -> orthographe d'origine
        self._stems: dict[str, str] = {}                    # radical « dia » -> clé de l'infinitif « kudia »
        self._parallels = Parallels([])                     # phrases traduites

    # ---------- chargement ----------
    def _load(self):
        with self._lock:
            if self._loaded:
                return
            for fr, words in COMMON.items():
                for w in words:
                    self._add(fr, w, "usage courant")
            pairs = []
            for name, label, _rank in WORDS:
                for r in read_jsonl(SOURCES / name):
                    lua = [r["lua"]] if isinstance(r["lua"], str) else r["lua"]
                    french = [r["fr"]] if isinstance(r["fr"], str) else r["fr"]
                    if max(len(x.split()) for x in lua + french) > 4:
                        pairs.append({"fr": french[0], "nat": lua[0], "label": label})
                        continue
                    for f in french:
                        for w in lua:                  # « bienvenue (à une personne) » répond à « bienvenue »
                            self._add(re.sub(r"\s*\([^)]*\)", "", f) if label.startswith("cours") else f, w, label)
                    if label.startswith("cours") and len(lua[0].split()) >= 2:
                        pairs.append({"fr": french[0], "nat": lua[0], "label": label})
            pairs += [{"fr": r["fr"], "nat": r["lua"], "label": "lexique tshiluba"} for r in read_jsonl(SOURCES / "paralleles.jsonl")]
            for k in self._lua:
                if k.startswith("ku") and " " not in k and len(k) >= 5:
                    self._stems.setdefault(k[2:], k)
            self._parallels = Parallels(pairs, lua_key, frozenset(_STOP), accept=_same_register)
            self._loaded = True
            log.info("Vocabulaire tshiluba : %d entrées françaises, %d mots tshiluba, %d phrases parallèles",
                     len(self._fr), len(self._lua), len(pairs))

    def _add(self, fr: str, lua: str, label: str):
        fk, lk = _fr_key(fr), lua_key(lua)
        if not fk or not lk:
            return
        words = self._fr.setdefault(fk, [])
        if lk not in (lua_key(w) for w in words):
            words.append(lua if key(fr)[:3] == key(lua)[:3] else lua[:1].lower() + lua[1:])
        senses = self._lua.setdefault(lk, [])
        if fk not in (_fr_key(s) for s in senses):
            senses.append(fr.lower() if not re.match(r"\w?[A-Z]{2}", fr) else fr)
        self._label.setdefault(lk, label)
        # les entrées du livre commencent par une majuscule : « Musame » -> « musame », sauf les noms propres
        name = fk == lk or key(fr)[:3] == key(lua)[:3]
        self._shown.setdefault(lk, lua if name else lua[:1].lower() + lua[1:])

    # ---------- recherche ----------
    def size(self) -> tuple[int, int]:
        self._load()
        return len(self._lua), len(self._parallels.pairs)

    def reverse(self, fr: str) -> list[str]:
        """Mots tshiluba pour un mot ou une expression en français (formes fléchies comprises)."""
        self._load()
        k = _fr_key(fr)
        if k in self._fr:
            return self._fr[k]
        if " " in k:
            return []
        return next((self._fr[c] for c in candidates(k) if c in self._fr), [])

    def lemma(self, word: str):
        """Clé du dictionnaire pour un mot tshiluba : « badia » -> « kudia », ou None."""
        self._load()
        k = lua_key(word)
        if k in self._lua or k in _NAMES:
            return k
        m = _SUBJECT.match(k)
        # du préfixe le plus long au plus court : le radical restant doit être un verbe connu
        for end in range(m.end(), 0, -1):
            stem = k[end:]
            if len(stem) >= 3 and _SUBJECT.fullmatch(k[:end]):
                for s in (stem, stem[:-1] + "a"):          # « baye », « tulonde » : finale -e
                    if s in self._stems:
                        return self._stems[s]
        return None

    def meaning(self, lua: str):
        """Sens français d'un mot ou d'une expression tshiluba, ou None."""
        self._load()
        k = self.lemma(lua) if " " not in lua.strip() else lua_key(lua)
        return " / ".join(self._lua[k][:4]) if k in self._lua else None

    def describe(self, lua: str):
        """{"word", "sens", "note", "source"} pour « que veut dire X ? », ou None."""
        self._load()
        k = self.lemma(lua) if " " not in lua.strip() else lua_key(lua)
        if k not in self._lua:
            return None
        same = k == lua_key(lua)
        return {"word": self._shown[k], "pos": None, "sens": ", ".join(self._lua[k][:4]),
                "note": None if same else f"forme de « {self._shown[k].lower()} »", "source": self._label[k]}

    def examples_for(self, text: str, limit: int = 14, sentences: int = 4) -> list[dict]:
        """Ancrage de l'IA pour un message (français ou tshiluba) : mots, puis phrases parallèles proches."""
        self._load()
        words = re.sub(r"\b[a-z]{1,2}'", " ", key(text)).split()
        out, seen, used = [], set(), set()
        # expressions de 1 à 3 mots (« saison des pluies », « muanda mutekete »)
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                g = " ".join(words[i:i + n])
                if g in seen or used & set(range(i, i + n)) or (n == 1 and (len(g) < 3 or g in _STOP)):
                    continue
                french = self.reverse(g)
                lk = None if french else (self.lemma(g) if n == 1 else lua_key(g))
                if french:
                    label = self._label.get(lua_key(french[0]), "glossaire tshiluba")
                    out.append({"texte": " / ".join(french[:3]), "sens": f"{g} ({label})"})
                elif lk in self._lua:
                    note = "" if lk == lua_key(g) else f", de « {self._shown[lk].lower()} »"
                    out.append({"texte": g, "sens": f"{' / '.join(self._lua[lk][:3])}{note} ({self._label[lk]})"})
                else:
                    continue
                seen.add(g)
                used |= set(range(i, i + n))
        return out[:limit] + self._parallels.examples_for_ai(text, sentences)


vocab_lua = VocabLua()
