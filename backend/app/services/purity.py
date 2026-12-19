"""Réponses sans mélange : repère les mots français (ou lingala, en tshiluba) glissés dans une réponse.

« Kende malamu na marché » -> « Kende malamu na zando ». Un mot n'est signalé que si la langue a un
équivalent connu : « téléphone » ou « Facebook », sans équivalent, restent permis.
  - mot courant isolé : remplacé tout de suite (vocabulaire de base, sans appel à l'IA) ;
  - sinon (verbe conjugué, pluriel, groupe de mots) : l'IA réécrit sa réponse avec les bons mots.
Les mots cités entre guillemets (« maison ») et les noms propres ne sont pas touchés.
"""
import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Optional

from .frenchforms import candidates
from .lexicon import COMMON_FR, key, lexicon

# mots outils français, absents des dictionnaires
_LINKS = {
    "ln": {"avec": "na", "et": "mpe", "mais": "kasi", "ou": "to", "pour": "po na", "aussi": "mpe", "alors": "bongo"},
    "lua": {"avec": "ne", "et": "ne", "mais": "kadi", "ou": "anyi", "pour": "bua", "aussi": "kabidi"},
    "sw": {"avec": "na", "et": "na", "mais": "lakini", "ou": "au", "pour": "kwa", "aussi": "pia"},
    "kg": {"avec": "na", "et": "na", "mais": "kansi", "pour": "sambu na", "aussi": "mpi"},
}
# emprunts que tout le monde emploie, ou dont l'équivalent du dictionnaire est rare ou faux
_ALLOWED = set("""papa kinshasa hotel universite aeroport zone excellence heure heures minute minutes message pharmacie
ambassade ambassadeur invitation anglais cent mille centre machine patron internet ordinateur photo video""".split())
_QUOTED = re.compile(r"«[^»]*»|\"[^\"]*\"|“[^”]*”")
MIN_VOCABULARY = 2000     # mots connus nécessaires pour juger qu'un mot est inventé
_TAG = re.compile(r"</?(?:fr|ln|sw|kg|lua)>", re.I)
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
# l'utilisateur parle d'un mot français : le citer est alors normal
_ABOUT_WORDS = re.compile(r"\b(?:francais|falanse|lifalanse|mfwalansa|kifaransa|mfualansa|traduction|traduire)\b")


@dataclass
class Foreign:
    word: str
    start: int
    end: int
    national: list[str]
    direct: bool            # remplaçable tel quel


def _plain(text: str) -> str:
    """Écriture courante, sans tons : kelási -> kelasi."""
    t = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", t).translate(str.maketrans("ɔɛƆƐ", "oeOE"))


class Purity:
    def __init__(self):
        self._lock = threading.Lock()
        self._direct: dict[str, dict[str, str]] = {}     # langue -> {mot étranger: mot de la langue}
        self._lua_forms: set[str] = set()
        self._national: dict[str, set[str]] = {}         # langue -> mots qui lui appartiennent

    def _load(self, lang: str) -> None:
        with self._lock:
            if lang in self._direct:
                return
            from .basics import BASICS
            from .hearing import for_lang
            from .vocab import _BASE
            from .vocab_kg import COMMON as COMMON_KG, vocab_kg
            from .vocab_lua import COMMON, vocab_lua

            def base(code):
                return {key(f): _plain(n) for _, pairs in _BASE.get(code, []) for f, n in pairs if " " not in key(f)}
            direct = base(lang)
            common = COMMON_FR if lang == "ln" else COMMON if lang == "lua" else COMMON_KG if lang == "kg" else {}
            direct = {**{key(f): _plain(n[0]) for f, n in common.items() if " " not in f}, **direct,
                      **_LINKS.get(lang, {})}
            national = {w for n in base(lang).values() for w in key(n).split()}
            for triggers, reply, _ in BASICS.get(lang, []):
                national.update(w for t in (*triggers, reply) for w in key(t).split())
            if lang == "ln":
                lexicon._load()
                national.update(w for k in lexicon._ln for w in k.split())
            elif lang == "lua":
                vocab_lua.size()
                lexicon._load()
                heard = for_lang("lua")
                heard._load()
                known = {w for w, n in heard._freq.items() if n >= 2} | set(vocab_lua._lua)
                # mots lingala passés dans une réponse tshiluba (« mingi », « mosala »)
                for fr, ln in base("ln").items():
                    if fr in direct and " " not in ln and len(ln) > 3 and key(ln) not in known:
                        direct.setdefault(key(ln), direct[fr])
                national.update(w for k in vocab_lua._lua for w in k.split())
            elif lang == "kg":
                vocab_kg.size()
                lexicon._load()
                national.update(w for k in vocab_kg._kg for w in k.split() if k not in vocab_kg._fr)
            # un mot qui existe dans la langue n'est jamais un mélange (« mama », « tata »)
            if lang == "lua":      # lingala, même s'il traîne dans quelques phrases du corpus
                direct["lelo"] = "lelu"
                national.discard("lelo")
            self._national[lang] = national
            self._direct[lang] = {f: n for f, n in direct.items() if f not in national and key(n) != f}

    def _equivalents(self, lang: str, k: str) -> list[str]:
        """Mots de la langue pour un mot français, formes fléchies comprises (« marchés » -> zando)."""
        from .vocab_kg import vocab_kg
        from .vocab_lua import vocab_lua
        for c in candidates(k):
            if c in self._direct[lang]:
                return [self._direct[lang][c]]
        if lang == "ln":
            found = next((w for w in map(lexicon.reverse, candidates(k)) if w), [])
        elif lang == "lua" and any(c in lexicon._fr for c in candidates(k)):   # vrai mot français
            found = vocab_lua.reverse(k)
        elif lang == "kg" and any(c in lexicon._fr for c in candidates(k)):
            found = vocab_kg.reverse(k)
        else:
            found = []
        return [_plain(w) for w in found[:3] if key(w) != k]

    def foreign(self, lang: str, text: str) -> list[Foreign]:
        """Mots étrangers de `text` (sans balises) qui ont un équivalent dans la langue."""
        self._load(lang)
        quoted = [m.span() for m in _QUOTED.finditer(text)]
        out = []
        for m in _WORD.finditer(text):
            w, k = m.group(0), key(m.group(0))
            if k in self._national[lang] or k in _ALLOWED or any(a <= m.start() < b for a, b in quoted):
                continue
            if k in self._direct[lang]:
                out.append(Foreign(w, *m.span(), [self._direct[lang][k]], True))
            # majuscule au milieu d'une phrase : nom propre
            elif len(k) > 3 and (w[0].islower() or re.search(r"(?:^|[.!?…:])\W*$", text[:m.start()])) and (words := self._equivalents(lang, k)):
                out.append(Foreign(w, *m.span(), words, False))
        return out

    @staticmethod
    def swap(text: str, found: list[Foreign]) -> str:
        for f in sorted(found, key=lambda f: -f.start):
            new = f.national[0]
            text = text[:f.start] + (new[:1].upper() + new[1:] if f.word[0].isupper() else new) + text[f.end:]
        return text

    def clean(self, lang: str, message: str, reply: str, rewrite=None) -> tuple[str, Optional[str]]:
        """(réponse sans mélange, nouvelle traduction française ou None si elle ne change pas).
        `rewrite(réponse, {mot étranger: équivalents})` : demande à l'IA -> {"reply", "reply_fr"} ou None."""
        if _ABOUT_WORDS.search(key(message)):
            return reply, None
        bare = _TAG.sub("", reply)
        found = self.foreign(lang, bare)
        if not found:
            return reply, None
        # deux mots étrangers de suite (« au marché », « bonne journée ») : un mot à mot serait faux
        group = any(not bare[a.end:b.start].strip() for a, b in zip(found, found[1:]))
        french = None
        if rewrite and (group or not all(f.direct for f in found)):
            new = rewrite(bare, {f.word: f.national for f in found})
            if new and new.get("reply"):
                text = _TAG.sub("", new["reply"])
                left = self.foreign(lang, text)
                if len(left) < len(found):
                    bare, found, french = text, left, new.get("reply_fr")
        return self.swap(bare, [f for f in found if f.direct]), french


    def invented(self, lang: str, text: str, message: str = "") -> list[str]:
        """Mots de `text` introuvables dans la langue (dictionnaires, corpus, formes conjuguées) : souvent
        inventés par l'IA (« kurantsha » pour « kusumba »). Pas en swahili : il faut un grand
        vocabulaire. Les mots de l'utilisateur, les citations et les noms propres sont ignorés."""
        from .hearing import for_lang
        from .vocab_kg import vocab_kg
        from .vocab_lua import lua_key, vocab_lua
        heard = for_lang(lang)
        if heard is None:
            return []
        heard._load()
        if len(heard._freq) < MIN_VOCABULARY:       # corpus absents (installation neuve) : on ne juge pas
            return []
        if lang == "lua" and not self._lua_forms:
            self._lua_forms = {lua_key(w) for w in heard._freq}
        said = set(key(message).split())
        out = []
        for m in _WORD.finditer(_QUOTED.sub(" ", _TAG.sub("", text))):
            w, k = m.group(0), key(m.group(0))
            if len(k) < 4 or w[0].isupper() or k in said or k in _ALLOWED or k in out:
                continue
            # « kukuambuluisha » : ku + ku (te) + ambuluisha, verbe connu avec un complément
            verb = re.sub(r"^ku(?:ku|mu|ba|tu|nu|di|ci|bi)(?=\w{4})", "ku", lua_key(w))
            known = (lua_key(w) in self._lua_forms or verb in self._lua_forms or vocab_lua.lemma(w)) if lang == "lua" \
                else vocab_kg.knows(k) if lang == "kg" else heard._known(k)
            if not known:
                out.append(k)
        return out


purity = Purity()
