#!/usr/bin/env python3
"""OkapiAI — Pipeline professionnel de construction du dataset Lingala (v1.0).

Construit un dataset multi-tâches de qualité publication à partir de toutes les
sources lingala présentes dans le dépôt OkapiAI :
  1. Wiktionnaire / Kaikki (dataset/sources/kaikki/kaikki.org-dictionary-Lingala.jsonl)
  2. LRSC — Lingala Read Speech Corpus (dataset/sources/lrsc/metadata.jsonl)
  3. Peace Corps — Lingala Livre du formateur 1986 (phrases_ln.jsonl & dialogues_qa.jsonl)
  4. Wikipédia Lingala (dataset/knowledge/*.jsonl)
  5. Données curatées OkapiAI (backend/app/services/{lexicon,basics,vocab,llm}.py)
  6. Clips YouTube locaux (dataset/clips/*/metadata.jsonl — isolés en staging non vérifié)

Principes de qualité appliqués :
  - Normalisation Unicode NFC + correction systématique ε (U+03B5 grec) -> ɛ (U+025B latin)
  - Double représentation : forme authentique avec tons (`lingala`) et forme normalisée (`lingala_plain`)
  - Extraction complète des phrases parallèles Kaikki (champ `translation`, tirets —/–/‒/-, retours ligne)
  - Nettoyage chirurgical OCR & filtrage linguistique strict sur Peace Corps (quarantaine traçable)
  - Déduplication exacte et normalisée avec fusion de provenance et priorisation des formes tonales
  - Découpage déterministe train / validation / test (80 / 10 / 10) sans fuite de données (zero leakage)
  - Préservation intégrale des splits officiels LRSC
  - Séparation stricte des données vérifiées vs staging audio non relu
  - Suite d'assertions QA automatisées + empreintes SHA-256 + Dataset Card Hugging Face

Usage :
    python tools/build_lingala_dataset.py
    python tools/build_lingala_dataset.py --out dataset/lingala_pro
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

DATASET_VERSION = "1.0.0"
DATASET_NAME = "okapiai-lingala-pro"

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dataset" / "lingala_pro"

# ---------------------------------------------------------------------------
# Normalisation linguistique & orthographique Lingala
# ---------------------------------------------------------------------------

POS_MAP = {
    "noun": ("NOUN", "nom"),
    "verb": ("VERB", "verbe"),
    "adj": ("ADJ", "adjectif"),
    "adv": ("ADV", "adverbe"),
    "name": ("PROPN", "nom propre"),
    "pron": ("PRON", "pronom"),
    "prep": ("ADP", "préposition"),
    "conj": ("CONJ", "conjonction"),
    "intj": ("INTJ", "interjection"),
    "num": ("NUM", "numéral"),
    "phrase": ("PHRASE", "expression"),
    "prefix": ("AFFIX", "préfixe"),
    "suffix": ("AFFIX", "suffixe"),
    "det": ("DET", "déterminant"),
    "particle": ("PART", "particule"),
    "character": ("SYM", "caractère"),
    "proverb": ("PROVERB", "proverbe"),
}

_FORM_OF_RE = re.compile(
    r"^(infinitif|pluriel|singulier|variante orthographique|variante|forme conjuguée|flexion) de\s+",
    re.I,
)

# Marqueurs forts de méta-texte pédagogique français / anglais dans Peace Corps
_PC_META_RE = re.compile(
    r"\b("
    r"preface|teacher'?s\s+manual|presentez|pr[eé]sentez|repetez|r[eé]p[eé]tez|"
    r"exercice|verificati\w*|v[eé]rificati\w*|transition|tranmition|stagiaire|"
    r"formateur|professeur|le[cç]on|dialogue\s*\d|module\s*\d|tableau|"
    r"remarque|attention|exemple|exemples|note\s*:|objectif|vocabulaire|"
    r"grammaire|conjugaison|pronom|verbe|phrase\s+suivante|r[eé]pond|"
    r"l'un\s+apr[eè]s\s+l'autre|fait\s+accompli|imm[eé]diat|materiel|mat[eé]riel|"
    r"semblable|page\s+\d|chapitre|appendix|introduction|acknowledg|copyright|"
    r"peace\s+corps|united\s+states|washington|edition|imprimerie|voir\s+page"
    r")\b",
    re.I,
)

# Mots-outils très fréquents en français (pour filtrer les consignes françaises du Peace Corps)
_FR_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "au", "aux",
    "est", "sont", "etre", "être", "avoir", "avec", "dans", "pour", "par",
    "sur", "sous", "chez", "mais", "donc", "car", "que", "qui", "quoi",
    "dont", "ou", "où", "ce", "cet", "cette", "ces", "son", "sa", "ses",
    "leur", "leurs", "notre", "votre", "nous", "vous", "ils", "elles",
    "je", "tu", "il", "elle", "on", "pas", "plus", "très", "tres", "tout",
    "tous", "toute", "toutes", "comme", "quand", "si", "aussi", "fait",
    "faire", "dit", "dire", "peut", "doit", "faut", "chaque", "apres",
    "après", "avant", "entre", "vers", "sans", "pendant", "selon", "autres",
    "autre", "meme", "même", "encore", "toujours", "jamais", "rien", "personne",
    "suivant", "suivante", "question", "questions", "reponse", "réponse",
    "reponses", "réponses", "demande", "demander", "indique", "montre",
    "utilise", "utiliser", "remplace", "remplacer", "continue", "continuer",
}

# Mots-outils / morphèmes courants du lingala parlé (Kinshasa / Peace Corps)
_LN_MARKERS = {
    "na", "ya", "te", "pe", "mpe", "nini", "wapi", "nani", "banani", "mingi",
    "malamu", "mabe", "mbote", "sango", "kombo", "nkombo", "lingala", "ngai",
    "nga", "yo", "ye", "biso", "bino", "bango", "oyo", "wana", "awa", "kuna",
    "lelo", "lobi", "sikoyo", "tango", "ntango", "ndako", "moto", "bato",
    "mwana", "bana", "mama", "tata", "mwasi", "basi", "mobali", "mibali",
    "mboka", "zando", "kelasi", "mosala", "mbongo", "mai", "mayi", "biloko",
    "eloko", "ndenge", "mpo", "po", "soki", "kaka", "penza", "mpenza", "ee",
    "te", "ve", "bongo", "tala", "yoka", "loba", "kende", "zonga", "kota",
    "bima", "lia", "mela", "lala", "sala", "somba", "teka", "yekola",
    "naza", "oza", "aza", "toza", "boza", "baza", "eza", "nazali", "ozali",
    "azali", "tozali", "bozali", "bazali", "ezali", "nalingi", "olingi",
    "alingi", "tolingi", "bolingi", "balingi", "nayebi", "oyebi", "ayebi",
    "ndeko", "moninga", "baninga", "mokolo", "mikolo", "sanza", "mbula",
    "butu", "tongo", "moi", "pokwa", "nzala", "mpasi", "esengo", "matondo",
    "matondi", "likambo", "makambo", "kitoko", "moke", "monene", "molai",
    "mokuse", "makasi", "malembe", "lisusu", "mosusu", "nyonso", "nionso",
    "moko", "mibale", "misato", "minei", "mitano", "motoba", "nsambo",
    "mwambe", "libwa", "zomi", "kinshasa", "bukavu", "zaire", "kongo",
    "lopitalo", "balabala", "motuka", "ebale", "nzela", "elamba", "bilamba",
    "mbisi", "nyama", "loso", "pondu", "makemba", "fufu", "mapa", "masanga",
    "pilipili", "matungulu", "nsoso", "mbwa", "kuku", "mesa", "kiti",
}

_LN_PREFIX_RE = re.compile(
    r"^(na|o|a|to|bo|ba|e)(zo|ko|zal|sal|kend|ling|yeb|yekol|somb|tek|mon|yok|lob|li|mel|lal|bot|kom|pes|tind|luk|pelis|kab|lamuk|bina|tang|seng|band|zong|kot|bim|fand|tambol)",
    re.I,
)


def clean_unicode(text: str) -> str:
    """Normalise en NFC, corrige ε grec -> ɛ latin et nettoie les espaces."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", text)
    # Correction critique détectée dans LRSC : ε grec (U+03B5) -> ɛ latin (U+025B)
    t = t.replace("\u03b5", "\u025b").replace("\u0395", "\u0190")
    t = t.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def to_plain(text: str) -> str:
    """Forme normalisée sans tons/diacritiques, minuscules, ɛ->e, ɔ->o."""
    t = clean_unicode(text).lower()
    t = t.replace("ɛ", "e").replace("ɔ", "o")
    t = "".join(
        c for c in unicodedata.normalize("NFD", t)
        if unicodedata.category(c) != "Mn"
    )
    t = re.sub(r"[^\w\s'-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" -'")
    return t


def has_tones_or_open_vowels(text: str) -> bool:
    """Indique si le texte contient des marques tonales ou voyelles ouvertes ɛ/ɔ."""
    if "ɛ" in text or "ɔ" in text or "Ɛ" in text or "Ɔ" in text:
        return True
    decomposed = unicodedata.normalize("NFD", text)
    return any(unicodedata.category(c) == "Mn" for c in decomposed)


def make_id(prefix: str, *parts: str) -> str:
    raw = "|".join(parts).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(raw).hexdigest()[:12]}"


def deterministic_split(group_key: str, train_ratio: float = 0.80, val_ratio: float = 0.10) -> str:
    """Attribue un split déterministe basé sur SHA-256 de la clé de groupe (zero leakage)."""
    h = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16)
    r = h / 0xFFFFFFFF
    if r < train_ratio:
        return "train"
    if r < train_ratio + val_ratio:
        return "validation"
    return "test"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Extraction des sources curatées internes OkapiAI (via AST — sans import FastAPI)
# ---------------------------------------------------------------------------

def load_okapi_curated() -> dict[str, Any]:
    """Lit proprement COMMON_FR, BASICS['ln'], _BASE['ln'], PHRASEBOOK['ln'], STYLE_EXAMPLES."""
    data: dict[str, Any] = {
        "common_fr": {},
        "basics_ln": [],
        "vocab_ln": [],
        "phrasebook_ln": [],
        "style_examples": [],
    }

    # 1. backend/app/services/lexicon.py -> COMMON_FR
    lex_path = ROOT / "backend" / "app" / "services" / "lexicon.py"
    if lex_path.exists():
        tree = ast.parse(lex_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "COMMON_FR":
                        data["common_fr"] = ast.literal_eval(node.value)

    # 2. backend/app/services/basics.py -> BASICS["ln"]
    basics_path = ROOT / "backend" / "app" / "services" / "basics.py"
    if basics_path.exists():
        tree = ast.parse(basics_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "BASICS":
                val = ast.literal_eval(node.value)
                data["basics_ln"] = val.get("ln", [])

    # 3. backend/app/services/vocab.py -> _BASE["ln"]
    vocab_path = ROOT / "backend" / "app" / "services" / "vocab.py"
    if vocab_path.exists():
        tree = ast.parse(vocab_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_BASE":
                val = ast.literal_eval(node.value)
                data["vocab_ln"] = val.get("ln", [])

    # 4. backend/app/services/llm.py -> PHRASEBOOK["ln"] & STYLE_EXAMPLES
    llm_path = ROOT / "backend" / "app" / "services" / "llm.py"
    if llm_path.exists():
        tree = ast.parse(llm_path.read_text(encoding="utf-8"))
        pb_text = ""
        style_text = ""
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "PHRASEBOOK":
                        pb_text = ast.literal_eval(node.value).get("ln", "")
                    elif isinstance(t, ast.Name) and t.id == "STYLE_EXAMPLES":
                        style_text = ast.literal_eval(node.value)

        # Parse PHRASEBOOK["ln"] lines like "- mbote = bonjour ; sango nini ? = quoi de neuf ?"
        for line in pb_text.splitlines():
            line = line.strip()
            if not line.startswith("-"):
                continue
            line = line.lstrip("- ").strip()
            for item in line.split(";"):
                if "=" not in item:
                    continue
                ln_part, fr_part = item.split("=", 1)
                ln_part = clean_unicode(re.sub(r"\(.*?\)", "", ln_part))
                fr_part = clean_unicode(fr_part)
                for ln_var in [x.strip() for x in ln_part.split("/") if x.strip()]:
                    if ln_var and fr_part:
                        data["phrasebook_ln"].append((ln_var, fr_part))

        # Parse STYLE_EXAMPLES
        blocks = re.findall(
            r"Utilisateur\s*:\s*«\s*(.+?)\s*»\s*\n\s*reply\s*:\s*«\s*(.+?)\s*»\s*\n\s*reply_fr\s*:\s*«\s*(.+?)\s*»",
            style_text,
        )
        for user_msg, reply_ln, reply_fr in blocks:
            data["style_examples"].append({
                "user": clean_unicode(user_msg),
                "reply": clean_unicode(reply_ln),
                "reply_fr": clean_unicode(reply_fr),
            })

    return data


# ---------------------------------------------------------------------------
# Nettoyage & validation Peace Corps (OCR 1986)
# ---------------------------------------------------------------------------

def looks_like_ocr_noise(text: str) -> Optional[str]:
    """Détecte les artefacts OCR typiques du manuel Peace Corps 1986.
    Retourne une raison de rejet ou None si le texte est propre."""
    if not text or len(text) < 3:
        return "too_short"
    if len(text) > 300:
        return "too_long"

    # Caractères OCR manifestement corrompus ou ponctuation anormale
    if re.search(r"[\\|{}\[\]<>^~`_*@#$%+=;:]", text):
        return "ocr_illegal_symbol"
    if not text[0].isupper():
        return "ocr_clipped_or_leading_junk"
    if re.match(r"^[A-Z]\s+[A-Z]", text):
        return "ocr_leading_speaker_or_caps"
    if re.search(r"[0O]{3,}|1{3,}|\.{3,}", text):
        return "ocr_repeated_glyphs"
    if re.search(r",,|!!|\?\?|\.-|-\.|'\.|\.'|\s-[a-z]", text):
        return "ocr_punctuation_noise"
    # Ponctuation collée au milieu d'un mot (ex: "Ndeni,e", "na.John", "otO16:1i", "Verific..tion")
    if re.search(r"[A-Za-zÀ-ÿɛɔ][.,!][A-Za-zÀ-ÿɛɔ]", text):
        return "ocr_midword_punctuation"
    # Majuscule isolée en plein milieu d'un mot minuscule (ex: "asuLoli", "OsoLbaki", "ZaTre")
    if re.search(r"[a-zà-ÿɛɔ][A-Z][a-zà-ÿɛɔ]", text):
        return "ocr_midword_uppercase"
    # Chiffre collé à une lettre ou chiffre isolé suspect ("1" lu à la place de "!")
    if re.search(r"[A-Za-zÀ-ÿɛɔ]\d|\d[A-Za-zÀ-ÿɛɔ]", text):
        return "ocr_alphanumeric_mix"
    if re.search(r"\b1\b", text):
        return "ocr_digit_as_exclamation"
    # Parenthèses de substitution pédagogique ex: "(z)", "(te)", "(21c"
    if "(" in text or ")" in text:
        return "pedagogical_placeholder_or_paren"
    # Point d'interrogation suivi d'une lettre minuscule (ex: "?ondu")
    if re.search(r"\?[a-z]", text):
        return "ocr_qmark_in_word"
    # Trop de chiffres ou ratio alphabétique trop faible
    letters = sum(c.isalpha() for c in text)
    digits = sum(c.isdigit() for c in text)
    if letters < 3 or letters / max(len(text), 1) < 0.72:
        return "low_alpha_ratio"
    if digits > 4:
        return "excessive_digits"
    # Fautes OCR connues et récurrentes dans Peace Corps
    if re.search(r"\b(cza|czalaki|oyc|czoyoka|franoais|zalrwa|moth|wald|kung|ditg|lyikabolelaki|esepaisaki|makembao|malamr|butul|mokel|tongc|masanra|penzae|stat?riairc|rer|robeti|zambelt|matungulv|sarl|eel|byo|nancnaki|ukckani|kcsala|kolial)\b", text, re.I):
        return "known_ocr_typo"
    # Mots composés uniquement de consonnes (>= 2 lettres, ex: "pc", "nr", "ml")
    tokens = re.findall(r"[A-Za-zÀ-ÿɛɔ']+", text)
    for tok in tokens:
        tl = tok.lower().strip("'")
        if len(tl) >= 2 and re.fullmatch(r"[bcdfghjklmnpqrstvwxz]+", tl):
            return "ocr_consonant_only_token"
        if len(tl) >= 4 and re.search(r"[bcdfghjklmnpqrstvwxz]{4,}", tl):
            if tl not in {"christ", "matchs", "sports", "francs", "francais", "français", "schwartz"}:
                return "impossible_consonant_cluster"
    # Lettre isolée suspecte en fin de phrase (ex: "Amerika. r")
    if re.search(r"[.?!]\s+[a-zA-Z]$", text):
        return "ocr_trailing_letter"
    return None


def classify_peace_corps_language(text: str) -> tuple[bool, str]:
    """Vérifie qu'une ligne Peace Corps est bien du lingala (pas une consigne française/anglaise)."""
    if _PC_META_RE.search(text):
        return False, "non_lingala_meta"

    # Numérotation de consigne en début de ligne (ex: "4. Presentez ...")
    if re.match(r"^\d+[\.)]\s+", text):
        return False, "numbered_instruction"

    # Trop de majuscules (titres / noms d'auteurs)
    words = re.findall(r"[A-Za-zÀ-ÿɛɔ'-]+", text)
    if not words:
        return False, "empty_tokens"
    upper_words = sum(1 for w in words if len(w) >= 2 and w.isupper())
    if upper_words >= 2 and upper_words / len(words) >= 0.5:
        return False, "allcaps_header"

    low_words = [to_plain(w) for w in words if len(w) >= 1]
    fr_hits = sum(1 for w in low_words if w in _FR_STOPWORDS)
    ln_hits = sum(
        1 for w in low_words
        if w in _LN_MARKERS or bool(_LN_PREFIX_RE.match(w))
    )

    # Si c'est clairement du français (plusieurs mots-outils français et pas/peu de lingala)
    if fr_hits >= 2 and fr_hits > ln_hits:
        return False, "french_sentence"
    if len(low_words) >= 3 and ln_hits == 0:
        return False, "no_lingala_signal"
    if len(low_words) <= 2 and ln_hits == 0:
        return False, "short_ambiguous_non_lingala"

    return True, "ok"


# Vocabulaire lingala de référence (sources propres) et noms propres fréquents de Peace Corps,
# remplis par init_peace_corps_filters() avant le traitement des dialogues et du monolingue.
_PC_LN_VOCAB: set[str] = set()
_PC_NAMES: set[str] = set()


def _plain_tokens(text: str) -> list[str]:
    return to_plain(text).replace("'", " ").replace("-", " ").split()


def init_peace_corps_filters(lexicon_rows: list[dict[str, Any]], parallel_rows: list[dict[str, Any]]) -> None:
    """Construit le vocabulaire de référence (lexique, corpus parallèle, LRSC) et la liste des
    noms propres récurrents du manuel (mots en majuscule en milieu de phrase, inconnus du lexique)."""
    _PC_LN_VOCAB.clear()
    _PC_NAMES.clear()
    texts = [r["lingala"] for r in lexicon_rows] + [r["lingala"] for r in parallel_rows]
    lrsc_path = ROOT / "dataset" / "sources" / "lrsc" / "metadata.jsonl"
    texts += [json.loads(l).get("lingala", "") for l in open(lrsc_path, encoding="utf-8") if l.strip()]
    for t in texts:
        _PC_LN_VOCAB.update(_plain_tokens(t))
        # Mot en majuscule en milieu de phrase dans une source propre : nom propre (Amerika, Kinshasa…)
        for i, w in enumerate(re.findall(r"[A-Za-zÀ-ÿɛɔ'-]+", t)):
            if i > 0 and len(w) > 1 and w[0].isupper() and w[1:].islower():
                _PC_NAMES.add(to_plain(w))

    caps: Counter = Counter()
    pc_dir = ROOT / "dataset" / "sources" / "peace_corps"
    for name, fields in (("phrases_ln.jsonl", ("texte",)), ("dialogues_qa.jsonl", ("question", "reponse"))):
        for l in open(pc_dir / name, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            for f in fields:
                for i, w in enumerate(re.findall(r"[A-Za-zÀ-ÿɛɔ'-]+", r.get(f, ""))):
                    if i > 0 and len(w) > 1 and w[0].isupper() and w[1:].islower():
                        caps[to_plain(w)] += 1
    _PC_NAMES.update(w for w, n in caps.items() if n >= 3 and len(w) <= 12 and w not in _PC_LN_VOCAB)
    # Entrées du lexique écrites avec une majuscule : noms de lieux et de personnes (Amerika, Kinshasa…)
    _PC_NAMES.update(to_plain(r["lingala"]) for r in lexicon_rows if r["lingala"][:1].isupper())


def peace_corps_residual_noise(text: str) -> Optional[str]:
    """Second filtre Peace Corps : titres de leçons, lignes d'exercices fusionnées, listes,
    et mots qui violent la phonotactique du lingala (syllabes ouvertes, pas de c/q/x/r,
    pas de consonne doublée) sans figurer dans le vocabulaire de référence : fautes d'OCR."""
    if re.search(r"\b[A-Z]{2,}\b|\bI\b", text):
        return "allcaps_token"
    if re.search(r"[.!]\s+[a-zà-ÿɛɔ]", text):
        return "merged_utterances"
    if re.search(r"\w-\s|\s-\w|\s-\s|/", text):
        return "list_or_hyphen_split"
    if re.search(r"[!?.,;][!,.;]|\w[!?]\w|&", text):
        return "ocr_punctuation_noise"
    if re.search(r",\s*$", text):
        return "truncated_trailing_comma"
    words = re.findall(r"[A-Za-zÀ-ÿɛɔ'-]+", text)
    plain_words = [to_plain(w) for w in words]
    if any(p in {"reponse", "question", "exercice", "lecon", "dialogue", "vocabulaire"} for p in plain_words):
        return "pedagogical_instruction"
    if any(len(p) == 1 and p not in {"a", "e", "o", "i"} for p in plain_words):
        return "stray_letter"
    for n in (2, 3):  # suite de mots répétée : ligne d'exercice dupliquée par l'OCR
        grams = [tuple(plain_words[i:i + n]) for i in range(len(plain_words) - n + 1)]
        if len(grams) != len(set(grams)):
            return "repeated_ngram"
    for i, (w, p) in enumerate(zip(words, plain_words)):
        if p in _PC_NAMES:
            continue
        # Mot lingala courant en majuscule au milieu de la ligne : deux lignes d'exercice collées
        if i > 0 and w[0].isupper() and p in _PC_LN_VOCAB:
            return "merged_drill_line"
        for x in p.replace("'", " ").replace("-", " ").split():
            if len(x) < 2 or x in _PC_LN_VOCAB:
                continue
            if re.search(r"[bcdfghjklmpqrstvwxz]$", x) or re.search(r"[cqxr]|([bdfgklmnpstvwyz])\1|ii|uu", x):
                return f"non_lingala_token:{x}"
    return None


def clean_peace_corps_text(text: str) -> str:
    """Nettoyage léger déterministe avant validation OCR."""
    t = clean_unicode(text)
    # Préfixes locuteurs F: / E: en début ou fin
    t = re.sub(r"^(?:[FEAB]\s*:\s*)+", "", t)
    t = re.sub(r"\s+[FE]\s*:\s*$", "", t)
    # "7" en fin de question à la place de "?" (classique OCR 1986)
    t = re.sub(r"\s+7\s*$", " ?", t)
    # Normalise l'espacement avant ? !
    t = re.sub(r"\s+([?!])", r" \1", t)
    t = re.sub(r"([a-zɛɔ])\?", r"\1 ?", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Module 1 : Lexique bilingue structuré (ln <-> fr)
# ---------------------------------------------------------------------------

def build_lexicon(okapi: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Construit le lexique unifié ln <-> fr et extrait les exemples Kaikki."""
    kaikki_path = ROOT / "dataset" / "sources" / "kaikki" / "kaikki.org-dictionary-Lingala.jsonl"
    wiki_lex_path = ROOT / "dataset" / "knowledge" / "lexique_wikipedia.jsonl"

    raw_kaikki = [json.loads(l) for l in open(kaikki_path, encoding="utf-8") if l.strip()]
    raw_wiki = [json.loads(l) for l in open(wiki_lex_path, encoding="utf-8") if l.strip()]

    # Index des sens propres par mot pour résoudre les renvois "Pluriel de ..." / "Infinitif de ..."
    own_glosses: dict[str, list[str]] = defaultdict(list)
    for r in raw_kaikki:
        w_key = to_plain(r.get("word", ""))
        for s in r.get("senses", []):
            for g in s.get("glosses", []):
                g_clean = clean_unicode(g).rstrip(".").strip()
                if g_clean and not _FORM_OF_RE.match(g_clean):
                    own_glosses[w_key].append(g_clean)

    # Stockage indexé par (lingala_plain, pos_universal) pour fusion intelligente
    entries_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    kaikki_examples_raw: list[dict[str, Any]] = []
    kaikki_examples_unparsed: list[dict[str, Any]] = []

    def upsert_entry(
        word: str,
        pos_raw: Optional[str],
        senses: list[str],
        source: str,
        license_name: str,
        quality_tier: str,
        ipa: Optional[list[str]] = None,
        forms: Optional[list[dict[str, Any]]] = None,
        noun_class: Optional[list[str]] = None,
        etymology: Optional[list[str]] = None,
        synonyms: Optional[list[str]] = None,
        antonyms: Optional[list[str]] = None,
        themes: Optional[list[str]] = None,
        is_inflected: bool = False,
        lemma_ref: Optional[str] = None,
        inflection_type: Optional[str] = None,
        register: str = "standard",
        note: Optional[str] = None,
    ) -> None:
        w = clean_unicode(word)
        w_plain = to_plain(w)
        if not w or not w_plain:
            return
        pos_u, pos_fr = POS_MAP.get((pos_raw or "").lower(), ("X", pos_raw or "autre"))
        k = (w_plain, pos_u)

        clean_senses = []
        seen_s = set()
        for s in senses:
            sc = clean_unicode(s).rstrip(".").strip()
            if sc and sc.lower() not in seen_s:
                seen_s.add(sc.lower())
                clean_senses.append(sc)
        if not clean_senses:
            return

        if k not in entries_by_key:
            entries_by_key[k] = {
                "id": make_id("lex", w_plain, pos_u),
                "lingala": w,
                "lingala_plain": w_plain,
                "has_tones": has_tones_or_open_vowels(w),
                "pos": pos_u,
                "pos_fr": pos_fr,
                "senses_fr": clean_senses,
                "ipa": list(dict.fromkeys(ipa or [])),
                "forms": forms or [],
                "noun_class": list(dict.fromkeys(noun_class or [])),
                "etymology": list(dict.fromkeys(etymology or [])),
                "synonyms": list(dict.fromkeys(synonyms or [])),
                "antonyms": list(dict.fromkeys(antonyms or [])),
                "themes": list(dict.fromkeys(themes or [])),
                "is_inflected_form": is_inflected,
                "lemma_ref": lemma_ref,
                "inflection_type": inflection_type,
                "register": register,
                "notes": [note] if note else [],
                "quality_tier": quality_tier,
                "sources": [source],
                "licenses": [license_name],
            }
        else:
            cur = entries_by_key[k]
            # Préférer la forme avec tons/voyelles ouvertes si l'existante n'en a pas
            if has_tones_or_open_vowels(w) and not cur["has_tones"]:
                cur["lingala"] = w
                cur["has_tones"] = True
            # Fusion des sens (les sources gold passent en premier)
            existing_low = {s.lower() for s in cur["senses_fr"]}
            if quality_tier == "gold" and cur["quality_tier"] != "gold":
                merged = list(clean_senses)
                for old_s in cur["senses_fr"]:
                    if old_s.lower() not in {x.lower() for x in merged}:
                        merged.append(old_s)
                cur["senses_fr"] = merged
                cur["quality_tier"] = "gold"
                if register == "kinshasa_courant":
                    cur["register"] = register
            else:
                for sc in clean_senses:
                    if sc.lower() not in existing_low:
                        cur["senses_fr"].append(sc)
                        existing_low.add(sc.lower())
            # Fusion des métadonnées enrichies
            for fld, vals in [
                ("ipa", ipa),
                ("noun_class", noun_class),
                ("etymology", etymology),
                ("synonyms", synonyms),
                ("antonyms", antonyms),
                ("themes", themes),
            ]:
                for v in (vals or []):
                    if v and v not in cur[fld]:
                        cur[fld].append(v)
            if forms:
                existing_f = {(f["form"], tuple(f.get("tags", []))) for f in cur["forms"]}
                for f in forms:
                    sig = (f["form"], tuple(f.get("tags", [])))
                    if sig not in existing_f:
                        cur["forms"].append(f)
                        existing_f.add(sig)
            if note and note not in cur["notes"]:
                cur["notes"].append(note)
            if source not in cur["sources"]:
                cur["sources"].append(source)
            if license_name not in cur["licenses"]:
                cur["licenses"].append(license_name)
            if not is_inflected:
                cur["is_inflected_form"] = False

    # 1. Traitement Kaikki Wiktionary (4 608 entrées)
    for r in raw_kaikki:
        word = clean_unicode(r.get("word", ""))
        pos = r.get("pos", "")
        senses_list = r.get("senses", [])

        ipas = [clean_unicode(s["ipa"]) for s in r.get("sounds", []) if s.get("ipa")]
        forms = [
            {"form": clean_unicode(f["form"]), "tags": f.get("tags", [])}
            for f in r.get("forms", [])
            if f.get("form")
        ]
        noun_classes = [clean_unicode(t) for t in r.get("raw_tags", []) if t]
        etyms = [clean_unicode(e) for e in r.get("etymology_texts", []) if e]
        syns = [clean_unicode(x["word"]) for x in r.get("synonyms", []) if x.get("word")]
        ants = [clean_unicode(x["word"]) for x in r.get("antonyms", []) if x.get("word")]

        glosses = []
        topics = []
        is_inflected = False
        lemma_ref = None
        inflection_type = None

        # Collecter les sens & extraire les exemples
        all_sense_examples = []
        for s in senses_list:
            for t in s.get("topics", []):
                if t:
                    topics.append(clean_unicode(t))
            form_of = s.get("form_of") or []
            for g in s.get("glosses", []):
                gc = clean_unicode(g).rstrip(".").strip()
                if not gc:
                    continue
                m = _FORM_OF_RE.match(gc)
                if m or form_of:
                    target = (form_of[0].get("word") if form_of else None) or (gc[m.end():].strip() if m else None)
                    if target:
                        target = clean_unicode(target)
                        if not lemma_ref:
                            lemma_ref = target
                            inflection_type = m.group(1).lower() if m else "form_of"
                        resolved = own_glosses.get(to_plain(target), [])
                        if resolved:
                            glosses.append(f"{gc} ({', '.join(resolved[:2])})")
                        else:
                            glosses.append(gc)
                else:
                    glosses.append(gc)

            for ex in s.get("examples", []):
                all_sense_examples.append(ex)

        # Déterminer si l'entrée est purement une forme fléchie
        if lemma_ref and all(_FORM_OF_RE.match(g) for s in senses_list for g in s.get("glosses", []) if g.strip()):
            is_inflected = True

        upsert_entry(
            word=word,
            pos_raw=pos,
            senses=glosses,
            source="Wiktionnaire (Kaikki.org)",
            license_name="CC BY-SA 4.0",
            quality_tier="silver",
            ipa=ipas,
            forms=forms,
            noun_class=noun_classes,
            etymology=etyms,
            synonyms=syns,
            antonyms=ants,
            themes=topics,
            is_inflected=is_inflected,
            lemma_ref=lemma_ref,
            inflection_type=inflection_type,
        )

        # Extraction intelligente des phrases d'exemple parallèles Kaikki
        idx = 0
        while idx < len(all_sense_examples):
            ex = all_sense_examples[idx]
            txt = clean_unicode(ex.get("text", ""))
            tr = clean_unicode(ex.get("translation", ""))
            ref = clean_unicode(ex.get("ref", ""))
            idx += 1
            if not txt:
                continue

            if tr:
                kaikki_examples_raw.append({
                    "word": word, "lingala": txt, "francais": tr, "citation": ref, "method": "translation_field"
                })
                continue

            # Cas 1 : Séparateur tiret (—, –, ‒, ―, ou " - ")
            sep_match = re.search(r"\s*(?:—|–|‒|―)\s*|\s+-\s+", txt)
            if sep_match:
                left = txt[:sep_match.start()].strip()
                right = txt[sep_match.end():].strip()
                if left and right:
                    kaikki_examples_raw.append({
                        "word": word, "lingala": left, "francais": right, "citation": ref, "method": "dash_split"
                    })
                    continue

            # Cas 2 : Retour à la ligne (ligne 1 = lingala, ligne 2 = français)
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if len(lines) == 2:
                kaikki_examples_raw.append({
                    "word": word, "lingala": lines[0], "francais": lines[1], "citation": ref, "method": "newline_split"
                })
                continue

            # Cas 3 : Paire sur deux éléments consécutifs (ex[i] = ln, ex[i+1] = fr sans translation)
            if idx < len(all_sense_examples):
                nxt = all_sense_examples[idx]
                nxt_txt = clean_unicode(nxt.get("text", ""))
                nxt_tr = clean_unicode(nxt.get("translation", ""))
                if nxt_txt and not nxt_tr and not re.search(r"—|–|‒|―|\n", nxt_txt):
                    # Heuristique : le 1er contient le mot-vedette (ou du lingala), le 2e contient du français
                    w_pl = to_plain(word).lstrip("-")
                    txt_pl = to_plain(txt)
                    nxt_words = [to_plain(w) for w in re.findall(r"[A-Za-zÀ-ÿɛɔ']+", nxt_txt)]
                    fr_score_nxt = sum(1 for w in nxt_words if w in _FR_STOPWORDS)
                    txt_words = [to_plain(w) for w in re.findall(r"[A-Za-zÀ-ÿɛɔ']+", txt)]
                    fr_score_txt = sum(1 for w in txt_words if w in _FR_STOPWORDS)
                    if (w_pl and w_pl in txt_pl) and fr_score_nxt >= 1 and fr_score_nxt > fr_score_txt:
                        kaikki_examples_raw.append({
                            "word": word, "lingala": txt, "francais": nxt_txt, "citation": ref, "method": "adjacent_pair"
                        })
                        idx += 1
                        continue

            kaikki_examples_unparsed.append({"word": word, "text": txt, "ref": ref, "reason": "no_french_translation_detected"})

    # 2. Traitement Wikipédia Lexique (115 entrées)
    for r in raw_wiki:
        word = clean_unicode(r.get("lingala", ""))
        fr = clean_unicode(r.get("francais", ""))
        pos = "phrase" if r.get("type") == "phrase" else None
        ipa = [clean_unicode(r["prononciation"])] if r.get("prononciation") else []
        upsert_entry(
            word=word,
            pos_raw=pos,
            senses=[fr],
            source="Wikipédia (fr.wikipedia.org/wiki/Lingala)",
            license_name="CC BY-SA 4.0",
            quality_tier="gold",
            ipa=ipa,
            note=clean_unicode(r.get("note", "")) or None,
        )

    # 3. Traitement Vocabulaire thématique OkapiAI (backend/app/services/vocab.py)
    for theme, pairs in okapi["vocab_ln"]:
        for fr, ln in pairs:
            pos = "verb" if theme == "Verbes" else ("num" if theme == "Nombres" else ("phrase" if len(ln.split()) > 2 else "noun"))
            upsert_entry(
                word=ln,
                pos_raw=pos,
                senses=[fr],
                source="OkapiAI Curated (vocab.py)",
                license_name="OkapiAI Project",
                quality_tier="gold",
                themes=[theme],
                register="kinshasa_courant",
            )

    # 4. Traitement COMMON_FR OkapiAI (Kinshasa courant avec tons)
    for fr, ln_list in okapi["common_fr"].items():
        for ln in ln_list:
            pos = "phrase" if len(ln.split()) > 1 else None
            upsert_entry(
                word=ln,
                pos_raw=pos,
                senses=[fr],
                source="OkapiAI Curated (lexicon.py COMMON_FR)",
                license_name="OkapiAI Project",
                quality_tier="gold",
                register="kinshasa_courant",
            )

    # Tri propre : gold d'abord, puis ordre alphabétique
    lexicon_rows = sorted(
        entries_by_key.values(),
        key=lambda x: (0 if x["quality_tier"] == "gold" else 1, x["lingala_plain"], x["pos"]),
    )
    return lexicon_rows, kaikki_examples_raw, kaikki_examples_unparsed


# ---------------------------------------------------------------------------
# Module 2 : Corpus parallèle de traduction (ln <-> fr)
# ---------------------------------------------------------------------------

def _strip_inline_citation(text: str) -> tuple[str, Optional[str]]:
    """Extrait une référence bibliographique en fin de phrase, ex: '(Kawata, 2004)', '(Pashi 1994)'."""
    patterns = [
        r"\s*\(([A-ZÀ-Ÿ][^()]{2,90}?\b(?:18|19|20)\d{2}[^()]{0,25})\)\s*$",
        r"\s*\(((?:Livre|Actes|Bible|Déclaration|Genèse|Ésaïe|Psaumes|Matthieu|Luc|Jean|Évangile|Proverbes|Ebale ya Kɔ́ngɔ)[^()]{2,90})\)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return text[:m.start()].strip(), m.group(1).strip()
    return text, None


def _classify_granularity(ln: str, fr: str) -> str:
    n_ln = len(ln.split())
    n_fr = len(fr.split())
    if n_ln >= 4 or n_fr >= 4 or ln.endswith((".", "?", "!")) or fr.endswith((".", "?", "!")):
        return "sentence"
    if n_ln >= 2 or n_fr >= 2:
        return "expression"
    return "word"


def build_parallel(
    okapi: dict[str, Any],
    lexicon_rows: list[dict[str, Any]],
    kaikki_examples: list[dict[str, Any]],
    kaikki_unparsed: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construit le corpus parallèle ln <-> fr (phrases + expressions + vocabulaire propre)."""
    candidates: list[dict[str, Any]] = []
    rejected_examples: list[dict[str, Any]] = list(kaikki_unparsed)

    def add_pair(
        ln: str,
        fr: str,
        source: str,
        license_name: str,
        domain: str,
        register: str,
        quality_score: float,
        citation: Optional[str] = None,
        force_granularity: Optional[str] = None,
    ) -> None:
        ln_c, cit1 = _strip_inline_citation(clean_unicode(ln))
        fr_c, cit2 = _strip_inline_citation(clean_unicode(fr))
        # Nettoyage des ellipses encyclopédiques en début/fin si présentes
        ln_c = re.sub(r"^\s*\[…\]\s*|\s*\[…\]\s*$", "", ln_c).strip()
        fr_c = re.sub(r"^\s*\[…\]\s*|\s*\[…\]\s*$", "", fr_c).strip()
        # Vérifications basiques
        if not ln_c or not fr_c:
            return
        ln_p = to_plain(ln_c)
        fr_p = to_plain(fr_c)
        if not ln_p or not fr_p:
            return
        if ln_p == fr_p and len(ln_p.split()) > 1:
            return
        # Écarter les notes métalinguistiques ("nyama en lingala littéraire...")
        if re.search(r"\ben lingala (littéraire|familier|parlé|classique)\b", ln_c, re.I):
            rejected_examples.append({"lingala": ln_c, "francais": fr_c, "reason": "metalinguistic_note"})
            return
        # Écarter les ratios de longueur extrêmes sur les phrases
        if len(ln_c) > 25 and (len(fr_c) / max(len(ln_c), 1) > 4.5 or len(ln_c) / max(len(fr_c), 1) > 4.5):
            rejected_examples.append({"lingala": ln_c, "francais": fr_c, "reason": "extreme_length_ratio"})
            return

        gran = force_granularity or _classify_granularity(ln_c, fr_c)
        candidates.append({
            "lingala": ln_c,
            "lingala_plain": ln_p,
            "francais": fr_c,
            "francais_plain": fr_p,
            "has_tones": has_tones_or_open_vowels(ln_c),
            "granularity": gran,
            "domain": domain,
            "register": register,
            "source": source,
            "license": license_name,
            "citation": citation or cit1 or cit2,
            "quality_score": round(quality_score, 3),
        })

    # 1. Exemples de phrases curatés OkapiAI (STYLE_EXAMPLES & BASICS replies & PHRASEBOOK)
    for ex in okapi["style_examples"]:
        add_pair(
            ex["reply"], ex["reply_fr"],
            source="OkapiAI Curated (llm.py STYLE_EXAMPLES)",
            license_name="OkapiAI Project",
            domain="conversation",
            register="kinshasa_courant",
            quality_score=1.0,
            force_granularity="sentence",
        )

    for _triggers, reply_ln, reply_fr in okapi["basics_ln"]:
        add_pair(
            reply_ln, reply_fr,
            source="OkapiAI Curated (basics.py)",
            license_name="OkapiAI Project",
            domain="conversation",
            register="kinshasa_courant",
            quality_score=1.0,
            force_granularity="sentence",
        )

    for ln_expr, fr_expr in okapi["phrasebook_ln"]:
        add_pair(
            ln_expr, fr_expr,
            source="OkapiAI Curated (llm.py PHRASEBOOK)",
            license_name="OkapiAI Project",
            domain="everyday",
            register="kinshasa_courant",
            quality_score=0.98,
        )

    for fr, ln_list in okapi["common_fr"].items():
        for ln in ln_list:
            add_pair(
                ln, fr,
                source="OkapiAI Curated (lexicon.py COMMON_FR)",
                license_name="OkapiAI Project",
                domain="everyday",
                register="kinshasa_courant",
                quality_score=0.98,
            )

    for theme, pairs in okapi["vocab_ln"]:
        for fr, ln in pairs:
            add_pair(
                ln, fr,
                source="OkapiAI Curated (vocab.py)",
                license_name="OkapiAI Project",
                domain=theme.lower(),
                register="kinshasa_courant",
                quality_score=0.97,
            )

    # 2. Exemples parallèles extraits de Kaikki Wiktionary (~600+ phrases authentiques avec tons)
    for ex in kaikki_examples:
        ln_t = ex["lingala"]
        fr_t = ex["francais"]
        # Vérifier qu'on n'a pas inversé ou gardé du texte non français dans fr_t
        if ex["method"] in ("newline_split", "adjacent_pair"):
            ln_words = [to_plain(w) for w in re.findall(r"[A-Za-zÀ-ÿɛɔ']+", ln_t)]
            fr_words = [to_plain(w) for w in re.findall(r"[A-Za-zÀ-ÿɛɔ']+", fr_t)]
            fr_in_ln = sum(1 for w in ln_words if w in _FR_STOPWORDS)
            fr_in_fr = sum(1 for w in fr_words if w in _FR_STOPWORDS)
            if len(fr_words) >= 4 and fr_in_fr == 0 and fr_in_ln >= 2:
                rejected_examples.append({"lingala": ln_t, "francais": fr_t, "reason": "suspected_language_mismatch"})
                continue
        score = 0.96 if ex["method"] == "translation_field" else (0.94 if ex["method"] == "dash_split" else 0.90)
        add_pair(
            ln_t, fr_t,
            source=f"Wiktionnaire (Kaikki.org, {ex['method']})",
            license_name="CC BY-SA 4.0",
            domain="dictionary_example",
            register="standard",
            quality_score=score,
            citation=ex.get("citation") or None,
        )

    # 3. Wikipédia Lingala lexique & phrases
    wiki_lex_path = ROOT / "dataset" / "knowledge" / "lexique_wikipedia.jsonl"
    for line in open(wiki_lex_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        add_pair(
            r["lingala"], r["francais"],
            source="Wikipédia (fr.wikipedia.org/wiki/Lingala)",
            license_name="CC BY-SA 4.0",
            domain="encyclopedic",
            register="standard",
            quality_score=0.96,
            force_granularity="sentence" if r.get("type") == "phrase" else None,
        )

    # 4. Lemmes propres du lexique Wiktionnaire (uniquement non-fléchis, sens concis <= 5 mots, sans gloses métalinguistiques)
    for entry in lexicon_rows:
        if entry["is_inflected_form"] or entry["pos"] in ("AFFIX", "SYM"):
            continue
        word = entry["lingala"]
        if word.startswith("-") or word.endswith("-"):
            continue
        first_sense = entry["senses_fr"][0]
        # Nettoyer parenthèses explicatives longues dans les gloses Wiktionnaire
        clean_s = re.sub(r"\s*\([^)]{20,}\)", "", first_sense).strip()
        if not clean_s or len(clean_s.split()) > 6:
            continue
        if _FORM_OF_RE.match(clean_s) or re.match(r"^(lettre|accord|classe|préfixe|suffixe|symbole)\b", clean_s, re.I):
            continue
        add_pair(
            word, clean_s,
            source=entry["sources"][0],
            license_name=entry["licenses"][0],
            domain=entry["themes"][0].lower() if entry["themes"] else "lexicon",
            register=entry["register"],
            quality_score=0.92 if entry["quality_tier"] == "gold" else 0.85,
            force_granularity="expression" if len(word.split()) > 1 else "word",
        )

    # Déduplication stricte sur (lingala_plain, francais_plain) — garder la meilleure version (score + tons)
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for c in candidates:
        k = (c["lingala_plain"], c["francais_plain"])
        if k not in dedup:
            dedup[k] = c
        else:
            prev = dedup[k]
            prev_rank = (prev["quality_score"], 1 if prev["has_tones"] else 0)
            cur_rank = (c["quality_score"], 1 if c["has_tones"] else 0)
            if cur_rank > prev_rank:
                dedup[k] = c

    # Splits déterministes sans fuite des deux côtés : les paires qui partagent une forme lingala
    # OU une traduction française forment un même groupe (composantes connexes), qui va entier
    # dans un seul split. Clé de groupe = plus petite forme lingala du groupe.
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ln_p, fr_p in dedup:
        ra, rb = find("ln::" + ln_p), find("fr::" + fr_p)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    group_key: dict[str, str] = {}
    for ln_p, _fr_p in dedup:
        root = find("ln::" + ln_p)
        group_key[root] = min(group_key.get(root, ln_p), ln_p)

    final_rows: list[dict[str, Any]] = []
    for k in sorted(dedup.keys()):
        row = dedup[k]
        split = deterministic_split(f"parallel::{group_key[find('ln::' + row['lingala_plain'])]}")
        final_rows.append({
            "id": make_id("par", row["lingala_plain"], row["francais_plain"]),
            "split": split,
            "lingala": row["lingala"],
            "lingala_plain": row["lingala_plain"],
            "francais": row["francais"],
            "has_tones": row["has_tones"],
            "granularity": row["granularity"],
            "domain": row["domain"],
            "register": row["register"],
            "quality_score": row["quality_score"],
            "source": row["source"],
            "license": row["license"],
            **({"citation": row["citation"]} if row.get("citation") else {}),
        })

    return final_rows, rejected_examples


# ---------------------------------------------------------------------------
# Module 3 : Dialogues conversationnels & SFT Chat
# ---------------------------------------------------------------------------

def build_dialogues(okapi: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construit le dataset de dialogues propres (OkapiAI curaté + Peace Corps nettoyé)."""
    pc_path = ROOT / "dataset" / "sources" / "peace_corps" / "dialogues_qa.jsonl"
    raw_pc = [json.loads(l) for l in open(pc_path, encoding="utf-8") if l.strip()]

    clean_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def try_add(
        question: str,
        answer: str,
        answer_fr: Optional[str],
        source: str,
        license_name: str,
        quality_tier: str,
        quality_score: float,
        lesson: Optional[str] = None,
        page: Optional[int] = None,
    ) -> None:
        q = clean_unicode(question)
        a = clean_unicode(answer)
        qp, ap = to_plain(q), to_plain(a)
        if not qp or not ap:
            return
        if (qp, ap) in seen_pairs:
            return
        seen_pairs.add((qp, ap))
        clean_rows.append({
            "id": make_id("dlg", qp, ap),
            "split": deterministic_split(f"dialogue::{qp}"),
            "question_ln": q,
            "question_plain": qp,
            "answer_ln": a,
            "answer_plain": ap,
            "answer_fr": clean_unicode(answer_fr) if answer_fr else None,
            "quality_tier": quality_tier,
            "quality_score": round(quality_score, 3),
            "source": source,
            "license": license_name,
            **({"lesson": lesson} if lesson else {}),
            **({"page": page} if page is not None else {}),
        })

    # 1. OkapiAI STYLE_EXAMPLES (Gold)
    for ex in okapi["style_examples"]:
        try_add(
            ex["user"], ex["reply"], ex["reply_fr"],
            source="OkapiAI Curated (llm.py STYLE_EXAMPLES)",
            license_name="OkapiAI Project",
            quality_tier="gold",
            quality_score=1.0,
        )

    # 2. OkapiAI BASICS["ln"] (Gold — garder les déclencheurs lingala authentiques)
    fr_only_triggers = {"bonjour", "salut", "merci", "au revoir"}
    for triggers, reply_ln, reply_fr in okapi["basics_ln"]:
        ln_triggers = [t for t in triggers if t.lower() not in fr_only_triggers]
        # Garder jusqu'à 3 variantes représentatives par intention pour éviter le sur-échantillonnage
        for trig in ln_triggers[:3]:
            q_fmt = trig[0].upper() + trig[1:]
            if any(w in trig.split() for w in ("nini", "wapi", "nani", "boni", "yo")) and not q_fmt.endswith("?"):
                q_fmt += " ?"
            try_add(
                q_fmt, reply_ln, reply_fr,
                source="OkapiAI Curated (basics.py)",
                license_name="OkapiAI Project",
                quality_tier="gold",
                quality_score=0.98,
            )

    # 3. Peace Corps dialogues_qa.jsonl (nettoyage chirurgical OCR + quarantaine)
    for r in raw_pc:
        q_raw = r.get("question", "")
        a_raw = r.get("reponse", "")
        q_score = float(r.get("qualite", 0.0))

        if q_score < 0.85:
            rejected_rows.append({**r, "rejection_reason": f"low_ocr_quality({q_score})"})
            continue

        q = clean_peace_corps_text(q_raw)
        a = clean_peace_corps_text(a_raw)

        # Une réponse qui contient un '?' dans Peace Corps est presque toujours une fusion OCR avec la question suivante
        if "?" in a:
            rejected_rows.append({**r, "rejection_reason": "merged_next_question_in_answer"})
            continue

        # Vérification OCR sur Q et A
        err_q = looks_like_ocr_noise(q)
        if err_q:
            rejected_rows.append({**r, "rejection_reason": f"question_{err_q}"})
            continue
        err_a = looks_like_ocr_noise(a)
        if err_a:
            rejected_rows.append({**r, "rejection_reason": f"answer_{err_a}"})
            continue

        # Vérification langue lingala sur Q et A
        ok_q, why_q = classify_peace_corps_language(q)
        if not ok_q:
            rejected_rows.append({**r, "rejection_reason": f"question_{why_q}"})
            continue
        ok_a, why_a = classify_peace_corps_language(a)
        if not ok_a:
            rejected_rows.append({**r, "rejection_reason": f"answer_{why_a}"})
            continue
        res_q = peace_corps_residual_noise(q)
        if res_q:
            rejected_rows.append({**r, "rejection_reason": f"question_{res_q}"})
            continue
        res_a = peace_corps_residual_noise(a)
        if res_a:
            rejected_rows.append({**r, "rejection_reason": f"answer_{res_a}"})
            continue

        # Réponse tronquée (ex: "Nabotamaki", "Tokomi na ngonga ya")
        if re.search(r"\b(ya|na|po|mpo)\s*$", a, re.I):
            rejected_rows.append({**r, "rejection_reason": "truncated_answer_dangling_preposition"})
            continue

        # S'assurer que la question finit par ? si elle contient un mot interrogatif
        if not q.endswith("?") and re.search(r"\b(nini|wapi|nani|banani|boni|boni)\b", q, re.I):
            q = q.rstrip(".") + " ?"

        try_add(
            q, a, None,
            source="Peace Corps Lingala (1986, cleaned)",
            license_name="Public Domain (U.S. Government Work)",
            quality_tier="silver",
            quality_score=min(0.92, q_score * 0.92),
            lesson=r.get("lecon") or None,
            page=r.get("page"),
        )

    clean_rows.sort(key=lambda x: (x["split"], 0 if x["quality_tier"] == "gold" else 1, x["id"]))
    return clean_rows, rejected_rows


# ---------------------------------------------------------------------------
# Module 4 : Corpus monolingue Lingala propre (LM / Tokenizer / ASR LM)
# ---------------------------------------------------------------------------

def build_monolingual(
    parallel_rows: list[dict[str, Any]],
    dialogue_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Construit le corpus monolingue lingala propre + le manifeste LRSC corrigé."""
    lrsc_path = ROOT / "dataset" / "sources" / "lrsc" / "metadata.jsonl"
    pc_phrases_path = ROOT / "dataset" / "sources" / "peace_corps" / "phrases_ln.jsonl"

    raw_lrsc = [json.loads(l) for l in open(lrsc_path, encoding="utf-8") if l.strip()]
    raw_pc = [json.loads(l) for l in open(pc_phrases_path, encoding="utf-8") if l.strip()]

    # 1. Manifeste LRSC normalisé (2 940 utterances, splits officiels préservés)
    lrsc_manifest: list[dict[str, Any]] = []
    # Map lingala_plain -> split officiel LRSC (priorité test > validation > train en cas de texte partagé entre locuteurs)
    lrsc_text_split: dict[str, str] = {}
    lrsc_best_entry: dict[str, dict[str, Any]] = {}
    split_priority = {"test": 3, "validation": 2, "train": 1}

    for r in raw_lrsc:
        text = clean_unicode(r.get("lingala", ""))
        text_plain = to_plain(text)
        split = r.get("split", "train")
        audio_rel = r.get("audio", "")
        audio_exists = (ROOT / "dataset" / audio_rel).exists() if audio_rel else False

        lrsc_manifest.append({
            "id": r.get("utterance_id") or make_id("lrsc", audio_rel, text_plain),
            "split": split,
            "speaker_id": r.get("speaker_id"),
            "gender": r.get("gender"),
            "duration_sec": round(float(r.get("duration") or 0.0), 3),
            "lingala": text,
            "lingala_plain": text_plain,
            "has_open_vowels": ("ɛ" in text or "ɔ" in text),
            "audio_relpath": audio_rel,
            "audio_exists_local": audio_exists,
            "verified": True,
            "source": r.get("source", "BantuLanguagesInitiative/LRSC"),
            "license": r.get("licence", "CC BY 4.0"),
        })

        if text_plain:
            prev_sp = lrsc_text_split.get(text_plain)
            if prev_sp is None or split_priority[split] > split_priority[prev_sp]:
                lrsc_text_split[text_plain] = split
            if text_plain not in lrsc_best_entry:
                lrsc_best_entry[text_plain] = {
                    "lingala": text,
                    "lingala_plain": text_plain,
                    "split": split,
                    "source": "LRSC (BantuLanguagesInitiative)",
                    "license": "CC BY 4.0",
                    "quality_tier": "gold",
                    "quality_score": 0.99,
                    "domain": "read_speech",
                }
            else:
                lrsc_best_entry[text_plain]["split"] = lrsc_text_split[text_plain]

    # Construction du corpus monolingue dédupliqué (indexé par lingala_plain)
    mono_by_plain: dict[str, dict[str, Any]] = {}
    for k, entry in lrsc_best_entry.items():
        mono_by_plain[k] = entry

    # 2. Nettoyage strict de Peace Corps phrases_ln.jsonl (4 579 lignes brutes)
    pc_rejected: list[dict[str, Any]] = []
    for r in raw_pc:
        raw_t = r.get("texte", "")
        q_score = float(r.get("qualite", 0.0))

        if q_score < 0.85:
            pc_rejected.append({**r, "rejection_reason": f"low_ocr_quality({q_score})"})
            continue

        t = clean_peace_corps_text(raw_t)
        err = looks_like_ocr_noise(t)
        if err:
            pc_rejected.append({**r, "rejection_reason": err})
            continue

        # Exiger au moins 3 mots pour le corpus monolingue (éviter les mots isolés ou fragments)
        words = re.findall(r"[A-Za-zÀ-ÿɛɔ'-]+", t)
        if len(words) < 3:
            pc_rejected.append({**r, "rejection_reason": "too_few_words"})
            continue

        # Exclure les lignes avec plusieurs questions/phrases fusionnées sans ponctuation cohérente
        if t.count("?") > 1 or re.search(r"\?\s+[A-Z]", t):
            pc_rejected.append({**r, "rejection_reason": "multiple_merged_utterances"})
            continue
        if re.search(r"\b(ya|na|po|mpo)\s*$", t, re.I):
            pc_rejected.append({**r, "rejection_reason": "truncated_dangling_preposition"})
            continue

        ok_lang, why_lang = classify_peace_corps_language(t)
        if not ok_lang:
            pc_rejected.append({**r, "rejection_reason": why_lang})
            continue
        residual = peace_corps_residual_noise(t)
        if residual:
            pc_rejected.append({**r, "rejection_reason": residual})
            continue

        tp = to_plain(t)
        if not tp:
            continue
        if tp in mono_by_plain:
            continue  # Déjà présent (ex: LRSC prioritaire)

        mono_by_plain[tp] = {
            "lingala": t,
            "lingala_plain": tp,
            "split": deterministic_split(f"mono::{tp}"),
            "source": "Peace Corps Lingala (1986, cleaned)",
            "license": "Public Domain (U.S. Government Work)",
            "quality_tier": "silver",
            "quality_score": round(min(0.92, q_score * 0.92), 3),
            "domain": "pedagogical_dialogue",
        }

    # 3. Ajouter les phrases parallèles (granularity == "sentence") & dialogues curatés non déjà présents
    for p in parallel_rows:
        if p["granularity"] != "sentence":
            continue
        tp = p["lingala_plain"]
        if tp not in mono_by_plain and len(tp.split()) >= 3:
            mono_by_plain[tp] = {
                "lingala": p["lingala"],
                "lingala_plain": tp,
                "split": p["split"],
                "source": p["source"],
                "license": p["license"],
                "quality_tier": "gold",
                "quality_score": p["quality_score"],
                "domain": p["domain"],
            }

    for d in dialogue_rows:
        for txt, tp in [(d["question_ln"], d["question_plain"]), (d["answer_ln"], d["answer_plain"])]:
            if tp not in mono_by_plain and len(tp.split()) >= 3:
                mono_by_plain[tp] = {
                    "lingala": txt,
                    "lingala_plain": tp,
                    "split": d["split"],
                    "source": d["source"],
                    "license": d["license"],
                    "quality_tier": d["quality_tier"],
                    "quality_score": d["quality_score"],
                    "domain": "dialogue",
                }

    mono_rows: list[dict[str, Any]] = []
    for tp in sorted(mono_by_plain.keys()):
        item = mono_by_plain[tp]
        txt = item["lingala"]
        mono_rows.append({
            "id": make_id("mono", tp),
            "split": item["split"],
            "lingala": txt,
            "lingala_plain": tp,
            "has_tones": has_tones_or_open_vowels(txt),
            "word_count": len(txt.split()),
            "char_count": len(txt),
            "domain": item["domain"],
            "quality_tier": item["quality_tier"],
            "quality_score": item["quality_score"],
            "source": item["source"],
            "license": item["license"],
        })

    return mono_rows, lrsc_manifest, pc_rejected


# ---------------------------------------------------------------------------
# Module 5 : Base de connaissances linguistiques & RAG (Wikipédia)
# ---------------------------------------------------------------------------

def build_knowledge() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Structure les tableaux de grammaire et sections encyclopédiques pour RAG."""
    gram_path = ROOT / "dataset" / "knowledge" / "grammaire_wikipedia.jsonl"
    sec_path = ROOT / "dataset" / "knowledge" / "wiki_lingala_sections.jsonl"

    raw_gram = [json.loads(l) for l in open(gram_path, encoding="utf-8") if l.strip()]
    raw_sec = [json.loads(l) for l in open(sec_path, encoding="utf-8") if l.strip()]

    # Regrouper les 67 lignes de grammaire en tableaux complets avec rendu Markdown RAG
    grouped: dict[str, dict[str, Any]] = {}
    for r in raw_gram:
        title = clean_unicode(r.get("tableau", "Tableau"))
        cols = [clean_unicode(c) for c in r.get("colonnes", [])]
        vals = [clean_unicode(v) for v in r.get("valeurs", [])]
        if title not in grouped:
            grouped[title] = {
                "title": title,
                "columns": cols,
                "rows": [],
                "source": r.get("source", "https://fr.wikipedia.org/wiki/Lingala"),
                "license": r.get("licence", "CC BY-SA 4.0"),
            }
        grouped[title]["rows"].append(vals)

    grammar_tables: list[dict[str, Any]] = []
    for title, g in grouped.items():
        cols = g["columns"]
        rows = g["rows"]
        # Construire un tableau Markdown propre pour l'injection RAG / LLM
        n_cols = max([len(cols)] + [len(row) for row in rows])
        header = cols + [""] * (n_cols - len(cols))
        md_lines = [
            f"### {title}",
            "| " + " | ".join(h or "—" for h in header) + " |",
            "| " + " | ".join("---" for _ in range(n_cols)) + " |",
        ]
        structured_rows = []
        for row in rows:
            padded = row + [""] * (n_cols - len(row))
            md_lines.append("| " + " | ".join(padded) + " |")
            structured_rows.append({
                (header[i] if header[i] else f"col_{i+1}"): padded[i]
                for i in range(n_cols)
            })
        grammar_tables.append({
            "id": make_id("gram", title),
            "table_name": title,
            "columns": header,
            "row_count": len(rows),
            "rows": structured_rows,
            "markdown_rag": "\n".join(md_lines),
            "language": "fr+ln",
            "source": g["source"],
            "license": g["license"],
        })

    # Sections encyclopédiques
    sections: list[dict[str, Any]] = []
    for r in raw_sec:
        sec_path_str = clean_unicode(r.get("section", ""))
        texte = clean_unicode(r.get("texte", ""))
        if not texte:
            continue
        top = sec_path_str.split(">")[0].strip().lower()
        cat = (
            "phonology" if any(k in sec_path_str.lower() for k in ("phon", "voyell", "conson", "ton", "accent"))
            else "orthography" if any(k in sec_path_str.lower() for k in ("orthograph", "écriture", "alphabet"))
            else "grammar" if any(k in sec_path_str.lower() for k in ("gramm", "class", "verb", "nom", "pronom", "syntax"))
            else "geography" if any(k in top for k in ("répartition", "dialecte"))
            else "history" if "histoire" in top or "classification" in top
            else "general"
        )
        sections.append({
            "id": make_id("wiki", sec_path_str),
            "section_path": sec_path_str,
            "category": cat,
            "text": texte,
            "word_count": len(texte.split()),
            "language": "fr+ln",
            "source": r.get("source", "https://fr.wikipedia.org/wiki/Lingala"),
            "license": r.get("licence", "CC BY-SA 4.0"),
        })

    return grammar_tables, sections


# ---------------------------------------------------------------------------
# Module 6 : Staging audio YouTube non vérifié (strictement isolé du gold)
# ---------------------------------------------------------------------------

def build_clips_staging() -> list[dict[str, Any]]:
    """Catalogue les clips audio lingala/mixtes locaux en staging non vérifié."""
    clips_dir = ROOT / "dataset" / "clips"
    staging: list[dict[str, Any]] = []
    if not clips_dir.exists():
        return staging

    for d in sorted(clips_dir.iterdir()):
        if not d.is_dir():
            continue
        mf = d / "metadata.jsonl"
        if not mf.exists():
            continue
        for idx, line in enumerate(open(mf, encoding="utf-8"), 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("lang") == "lua" or "tshiluba" in r:
                continue
            audio_rel = r.get("audio", "")
            audio_exists = (ROOT / "dataset" / audio_rel).exists() if audio_rel else False
            start = float(r.get("start") or 0.0)
            end = float(r.get("end") or 0.0)
            dur = round(max(0.0, end - start), 3)
            staging.append({
                "id": make_id("clip", r.get("video_id", d.name), str(idx), audio_rel),
                "video_id": r.get("video_id", d.name),
                "title": clean_unicode(r.get("title", "")),
                "audio_relpath": audio_rel,
                "audio_exists_local": audio_exists,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "duration_sec": dur,
                "detected_lang": r.get("lang") or "unknown",
                "p_ln": r.get("p_ln"),
                "asr_caption_raw": clean_unicode(r.get("asr_fr", "")),
                "asr_caption_lang": r.get("asr_lang"),
                "ln_spans_auto": [clean_unicode(s) for s in (r.get("ln_spans") or []) if s],
                "lingala_verified": clean_unicode(r.get("lingala", "")),
                "francais_verified": clean_unicode(r.get("francais", "")),
                "verified": not bool(r.get("needs_review", True)),
                "status": "verified" if not r.get("needs_review", True) else "needs_human_review",
                "source": f"YouTube clip ({r.get('video_id', d.name)})",
                "license": "Third-party YouTube audio (research/internal staging only)",
            })
    return staging


# ---------------------------------------------------------------------------
# Export CSV Lexique & formats spécialisés (NLLB-200, SFT Chat, OkapiAI)
# ---------------------------------------------------------------------------

def write_lexicon_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id", "lingala", "lingala_plain", "has_tones", "pos", "pos_fr",
        "senses_fr", "ipa", "noun_class", "forms", "synonyms", "antonyms",
        "themes", "is_inflected_form", "lemma_ref", "register", "quality_tier",
        "sources", "licenses",
    ]
    # utf-8-sig pour ouverture impeccable sous Excel Windows avec ɛ/ɔ et tons
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({
                "id": r["id"],
                "lingala": r["lingala"],
                "lingala_plain": r["lingala_plain"],
                "has_tones": r["has_tones"],
                "pos": r["pos"],
                "pos_fr": r["pos_fr"],
                "senses_fr": " ; ".join(r["senses_fr"]),
                "ipa": " ; ".join(r["ipa"]),
                "noun_class": " ; ".join(r["noun_class"]),
                "forms": " ; ".join(f"{x['form']} ({','.join(x.get('tags', []))})" for x in r["forms"]),
                "synonyms": " ; ".join(r["synonyms"]),
                "antonyms": " ; ".join(r["antonyms"]),
                "themes": " ; ".join(r["themes"]),
                "is_inflected_form": r["is_inflected_form"],
                "lemma_ref": r["lemma_ref"] or "",
                "register": r["register"],
                "quality_tier": r["quality_tier"],
                "sources": " ; ".join(r["sources"]),
                "licenses": " ; ".join(r["licenses"]),
            })


def make_nllb_pairs(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Format bidirectionnel compatible avec backend/training/train_nllb.py."""
    out = []
    for r in rows:
        out.append({"src_lang": "ln", "tgt_lang": "fr", "src": r["lingala"], "tgt": r["francais"]})
        out.append({"src_lang": "fr", "tgt_lang": "ln", "src": r["francais"], "tgt": r["lingala"]})
    return out


def make_chat_sft(dialogue_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format SFT standard (OpenAI / Hugging Face TRL messages)."""
    sys_prompt = (
        "Tu es OkapiAI, un assistant professionnel spécialisé en lingala (RDC). "
        "Réponds de manière naturelle, claire et respectueuse en lingala."
    )
    out = []
    for r in dialogue_rows:
        out.append({
            "id": r["id"],
            "split": r["split"],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": r["question_ln"]},
                {"role": "assistant", "content": r["answer_ln"]},
            ],
            "metadata": {
                "answer_fr": r["answer_fr"],
                "quality_tier": r["quality_tier"],
                "source": r["source"],
                "license": r["license"],
            },
        })
    return out


# ---------------------------------------------------------------------------
# Suite de validation QA automatisée
# ---------------------------------------------------------------------------

def run_qa_checks(
    out_dir: Path,
    lexicon_rows: list[dict[str, Any]],
    parallel_rows: list[dict[str, Any]],
    dialogue_rows: list[dict[str, Any]],
    mono_rows: list[dict[str, Any]],
    lrsc_manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exécute des assertions qualité strictes sur tout le dataset généré."""
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, details: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "details": details})

    # 1. Zéro epsilon grec (U+03B5) résiduel dans tous les fichiers générés hors quarantaine
    greek_eps_files = []
    for p in sorted(out_dir.rglob("*.jsonl")):
        if "quarantine" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8")
        if "\u03b5" in txt:
            greek_eps_files.append(str(p.relative_to(out_dir)))
    check(
        "no_greek_epsilon_leak",
        len(greek_eps_files) == 0,
        "0 Greek U+03B5 remaining across all clean JSONL files" if not greek_eps_files else f"Found in: {greek_eps_files}",
    )

    # 2. Normalisation Unicode NFC sur tous les fichiers propres
    non_nfc = []
    for p in sorted(out_dir.rglob("*.jsonl")):
        if "quarantine" in p.parts:
            continue
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if line != unicodedata.normalize("NFC", line):
                non_nfc.append(f"{p.relative_to(out_dir)}:{i}")
                break
    check("unicode_nfc_normalized", len(non_nfc) == 0, "All clean JSONL files strictly NFC" if not non_nfc else f"Non-NFC: {non_nfc}")

    # 3. Zero cross-split leakage (parallel, dialogues, monolingual)
    for name, rows, key_fn in [
        ("parallel", parallel_rows, lambda r: r["lingala_plain"]),
        ("parallel_fr", parallel_rows, lambda r: to_plain(r["francais"])),
        ("dialogues", dialogue_rows, lambda r: r["question_plain"]),
        ("monolingual", mono_rows, lambda r: r["lingala_plain"]),
    ]:
        by_sp = defaultdict(set)
        for r in rows:
            by_sp[r["split"]].add(key_fn(r))
        tv = len(by_sp["train"] & by_sp["validation"])
        tt = len(by_sp["train"] & by_sp["test"])
        vt = len(by_sp["validation"] & by_sp["test"])
        total_leak = tv + tt + vt
        check(
            f"zero_split_leakage_{name}",
            total_leak == 0,
            f"train∩val={tv}, train∩test={tt}, val∩test={vt}",
        )

    # 4. Zéro doublon d'ID dans chaque module
    for name, rows in [
        ("lexicon", lexicon_rows),
        ("parallel", parallel_rows),
        ("dialogues", dialogue_rows),
        ("monolingual", mono_rows),
        ("lrsc_manifest", lrsc_manifest),
    ]:
        ids = [r["id"] for r in rows]
        dups = len(ids) - len(set(ids))
        check(f"unique_ids_{name}", dups == 0, f"{len(ids)} rows, {dups} duplicate IDs")

    # 5. Champs obligatoires non vides + licence renseignée sur 100 % des entrées
    missing_lic = sum(
        1 for rows in (parallel_rows, dialogue_rows, mono_rows, lrsc_manifest)
        for r in rows if not r.get("license")
    ) + sum(1 for r in lexicon_rows if not r.get("licenses"))
    check("complete_license_attribution", missing_lic == 0, f"Missing license entries: {missing_lic}")

    empty_text = (
        sum(1 for r in parallel_rows if not r["lingala"] or not r["francais"])
        + sum(1 for r in dialogue_rows if not r["question_ln"] or not r["answer_ln"])
        + sum(1 for r in mono_rows if not r["lingala"])
    )
    check("no_empty_text_fields", empty_text == 0, f"Empty text fields: {empty_text}")

    # 6. Validation parsing JSONL intégrale de chaque fichier
    json_errors = []
    total_files = 0
    for p in sorted(out_dir.rglob("*.jsonl")):
        total_files += 1
        try:
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    json.loads(line)
        except Exception as e:
            json_errors.append(f"{p.name}: {e}")
    check("valid_jsonl_syntax", len(json_errors) == 0, f"Validated {total_files} JSONL files, errors={len(json_errors)}")

    all_passed = all(c["passed"] for c in checks)
    return {
        "dataset_name": DATASET_NAME,
        "version": DATASET_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "overall_status": "PASS" if all_passed else "FAIL",
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Génération du README (Hugging Face Dataset Card) & dataset_info.json
# ---------------------------------------------------------------------------

def generate_dataset_card(stats: dict[str, Any], qa: dict[str, Any]) -> str:
    lex_s = stats["modules"]["lexicon"]
    par_s = stats["modules"]["parallel"]
    dlg_s = stats["modules"]["dialogues"]
    mon_s = stats["modules"]["monolingual"]
    kno_s = stats["modules"]["knowledge"]
    spc_s = stats["modules"]["speech"]
    qur_s = stats["quarantine"]

    return f"""---
language:
  - ln
  - fr
multilinguality:
  - bilingual
  - monolingual
task_categories:
  - translation
  - text-generation
  - conversational
  - automatic-speech-recognition
  - question-answering
tags:
  - lingala
  - congo
  - drc
  - bantu
  - low-resource
  - okapiai
  - nllb
  - asr
  - sft
pretty_name: OkapiAI Professional Lingala Multi-Task Dataset (v{DATASET_VERSION})
license: other
---

# OkapiAI — Dataset Professionnel Lingala (v{DATASET_VERSION})

Un dataset **multi-tâches, nettoyé, normalisé, dédupliqué et traçable** pour le **lingala** (`ln` / `lin_Latn`), construit de manière 100 % reproductible à partir des corpus du projet **OkapiAI** (`tools/build_lingala_dataset.py`).

> **Statut Qualité (QA automatisé) :** `{qa["overall_status"]}` ({qa["checks_passed"]}/{qa["checks_total"]} vérifications réussies — zéro fuite entre splits, zéro `ε` grec résiduel, normalisation Unicode NFC stricte, licences tracées par ligne).

---

## Vue d'ensemble quantitative

| Module | Fichiers principaux | Volume propre | Splits (`train` / `val` / `test`) | Usages recommandés |
|---|---|---:|---|---|
| **1. Lexique bilingue (`ln ↔ fr`)** | `lexicon/lexicon_ln_fr.jsonl`, `.csv` | **{lex_s["total_entries"]:,}** entrées ({lex_s["with_tones"]:,} avec tons, {lex_s["with_ipa"]:,} avec API) | Référence complète | Dictionnaire, lemmatisation, RAG, apprentissage |
| **2. Traduction parallèle (`ln ↔ fr`)** | `parallel/{{train,validation,test}}.jsonl`, `nllb_*.jsonl` | **{par_s["total_pairs"]:,}** paires ({par_s["by_granularity"].get("sentence", 0):,} phrases, {par_s["by_granularity"].get("expression", 0):,} expressions, {par_s["by_granularity"].get("word", 0):,} mots) | {par_s["splits"].get("train", 0):,} / {par_s["splits"].get("validation", 0):,} / {par_s["splits"].get("test", 0):,} | Fine-tuning **NLLB-200**, évaluation MT (BLEU/chrF++) |
| **3. Dialogues & SFT Chat (`ln`)** | `dialogues/{{train,validation,test}}.jsonl`, `chat_sft.jsonl`, `okapi_dialogue.jsonl` | **{dlg_s["total_dialogues"]:,}** échanges Q/R ({dlg_s["by_tier"].get("gold", 0):,} gold, {dlg_s["by_tier"].get("silver", 0):,} silver) | {dlg_s["splits"].get("train", 0):,} / {dlg_s["splits"].get("validation", 0):,} / {dlg_s["splits"].get("test", 0):,} | Chatbot conversationnel, fine-tuning LLM (LoRA/SFT) |
| **4. Corpus monolingue (`ln`)** | `monolingual/{{train,validation,test}}.jsonl`, `corpus_ln.txt` | **{mon_s["total_sentences"]:,}** phrases uniques ({mon_s["total_words"]:,} mots) | {mon_s["splits"].get("train", 0):,} / {mon_s["splits"].get("validation", 0):,} / {mon_s["splits"].get("test", 0):,} | Modèle de langue, tokenizer BPE/SentencePiece, ASR LM |
| **5. Connaissances & Grammaire** | `knowledge/grammar_tables.jsonl`, `encyclopedia_sections.jsonl` | **{kno_s["grammar_tables"]}** tableaux ({kno_s["grammar_rows"]} lignes) + **{kno_s["encyclopedia_sections"]}** sections | Base RAG | Ancrage grammatical LLM, recherche documentaire |
| **6. Voix / ASR (`speech/`)** | `speech/lrsc_manifest.jsonl` + `clips_unverified_staging.jsonl` | **{spc_s["lrsc_utterances"]:,}** énoncés LRSC vérifiés ({spc_s["lrsc_hours"]} h, {spc_s["lrsc_speakers"]} locuteurs) + **{spc_s["staging_clips"]:,}** clips YouTube en staging | LRSC officiel : {spc_s["lrsc_splits"].get("train", 0):,} / {spc_s["lrsc_splits"].get("validation", 0):,} / {spc_s["lrsc_splits"].get("test", 0):,} | ASR (MMS / Whisper) & TTS (VITS) |

---

## Arborescence du dataset

```text
dataset/lingala_pro/
├── README.md                          # Cette fiche dataset (standard Hugging Face)
├── dataset_info.json                  # Métadonnées complètes, statistiques & empreintes SHA-256
├── qa_report.json                     # Rapport d'audit qualité automatisé
├── lexicon/
│   ├── lexicon_ln_fr.jsonl            # Lexique structuré (tons, plain, POS, IPA, classes nominales, formes)
│   └── lexicon_ln_fr.csv              # Export Excel / pandas (UTF-8 BOM)
├── parallel/
│   ├── all.jsonl                      # Corpus parallèle complet dédupliqué
│   ├── train.jsonl                    # Split train (80 %, zero leakage)
│   ├── validation.jsonl               # Split validation (10 %)
│   ├── test.jsonl                     # Split test (10 %)
│   ├── sentences_only.jsonl           # Uniquement phrases & expressions (hors mots isolés)
│   ├── nllb_train.jsonl               # Format bidirectionnel prêt pour backend/training/train_nllb.py
│   ├── nllb_validation.jsonl          # Validation bidirectionnelle NLLB-200
│   └── nllb_test.jsonl                # Test bidirectionnel NLLB-200
├── dialogues/
│   ├── all.jsonl                      # Paires question / réponse nettoyées
│   ├── train.jsonl                    # Split train (80 %)
│   ├── validation.jsonl               # Split validation (10 %)
│   ├── test.jsonl                     # Split test (10 %)
│   ├── okapi_dialogue.jsonl           # Format natif OkapiAI ({{lang, message, reponse}})
│   └── chat_sft.jsonl                 # Format SFT OpenAI / Hugging Face TRL (`messages`)
├── monolingual/
│   ├── train.jsonl                    # Phrases lingala train (LRSC train + extras nettoyés)
│   ├── validation.jsonl               # Phrases lingala validation (LRSC val + extras)
│   ├── test.jsonl                     # Phrases lingala test (LRSC test + extras)
│   └── corpus_ln.txt                  # Texte brut (1 phrase/ligne) pour SentencePiece / KenLM
├── knowledge/
│   ├── grammar_tables.jsonl           # 10 tableaux de grammaire + rendu Markdown RAG
│   └── encyclopedia_sections.jsonl    # 34 sections linguistiques catégorisées
├── speech/
│   ├── lrsc_manifest.jsonl            # Manifeste LRSC normalisé (audio_exists_local tracé)
│   └── clips_unverified_staging.jsonl # 2 393 clips YouTube locaux (verified=false, hors gold)
└── quarantine/                        # Audit transparent des lignes filtrées
    ├── peace_corps_phrases_rejected.jsonl
    ├── peace_corps_dialogues_rejected.jsonl
    └── kaikki_examples_unparsed.jsonl
```

---

## Méthodologie de nettoyage et d'ingénierie des données

1. **Standardisation Unicode & orthographe lingala :**
   - Normalisation stricte **NFC** sur 100 % des sorties.
   - Correction de **422 occurrences de l'epsilon grec `ε` (`U+03B5`)** dans LRSC vers la lettre latine ouverte **`ɛ` (`U+025B`)**.
   - Double représentation systématique : `lingala` (orthographe authentique avec tons/voyelles ouvertes `ɛ`/`ɔ`) et `lingala_plain` (normalisée sans tons pour l'indexation, le matching tolérant et la déduplication).
2. **Extraction enrichie des phrases parallèles Wiktionnaire (Kaikki) :**
   - Extraction des traductions depuis le champ `translation`, les séparateurs typographiques (`—`, `–`, `‒`, `―`, ` - `), les exemples multi-lignes (`\\n`) et les paires adjacentes, avec extraction automatique des citations bibliographiques (`citation`).
3. **Filtrage chirurgical OCR & langue sur Peace Corps (1986) :**
   - Suppression des consignes pédagogiques françaises/anglaises (`Présentez`, `Répétez`, `Préface`, etc.), des artefacts OCR (`00000`, majuscules intra-mots, ponctuation brisée, fusions de questions/réponses, exercices à trous).
   - Second filtre : titres de leçons en majuscules, lignes d'exercices collées ou répétées, listes à tirets, et mots absents du vocabulaire de référence (lexique, corpus parallèle, LRSC) qui violent la phonotactique du lingala (syllabe finale fermée, `c`/`q`/`x`/`r`, consonne doublée) : des fautes d'OCR comme `kcsala` ou `questicn`.
   - Les dialogues Peace Corps restent en niveau `silver` : exercices scolaires sans traduction française (`answer_fr` vide), avec des fautes d'OCR résiduelles possibles sur les voyelles (`no` pour `na`). Filtrez sur `quality_tier == "gold"` pour un jeu irréprochable.
   - **Traçabilité totale :** {qur_s["peace_corps_phrases_rejected"]:,} phrases Peace Corps et {qur_s["peace_corps_dialogues_rejected"]:,} dialogues rejetés sont conservés dans `quarantine/` avec leur `rejection_reason` explicite.
4. **Découpage sans fuite (`zero leakage`) :**
   - Splits déterministes basés sur le hachage SHA-256 de la forme normalisée (`lingala_plain` / `question_plain`), garantissant qu'aucune variante d'une même phrase ne figure à la fois dans `train` et `test`.
   - Pour le corpus parallèle, les paires qui partagent une forme lingala **ou** une traduction française forment un seul groupe (composantes connexes) : aucune fuite non plus côté français, ce qui garde honnêtes les scores français → lingala.
   - Préservation des splits officiels par locuteur de **LRSC** dans `speech/` et `monolingual/`.
5. **Séparation stricte vérifié vs non vérifié :**
   - Les {spc_s["staging_clips"]:,} clips audio YouTube non relus (`needs_review: true`) ne contaminent **aucun** jeu d'entraînement : ils sont indexés à part dans `speech/clips_unverified_staging.jsonl`.

---

## Exemples d'utilisation

### 1. Entraîner NLLB-200 directement dans OkapiAI
```bash
cd backend
python -m training.train_nllb --data ../dataset/lingala_pro/parallel/nllb_train.jsonl --epochs 5
```

### 2. Charger avec Hugging Face `datasets` (Python)
```python
from datasets import load_dataset

# Traduction parallèle
mt = load_dataset("json", data_files={{
    "train": "dataset/lingala_pro/parallel/train.jsonl",
    "validation": "dataset/lingala_pro/parallel/validation.jsonl",
    "test": "dataset/lingala_pro/parallel/test.jsonl",
}})

# Fine-tuning LLM conversationnel (SFT)
sft = load_dataset("json", data_files="dataset/lingala_pro/dialogues/chat_sft.jsonl", split="train")
```

### 3. Reconstruire le dataset de façon reproductible
```bash
python tools/build_lingala_dataset.py
```

---

## Sources, licences et attribution

Chaque ligne conserve son champ `source` et `license` (ou `sources` / `licenses`). **Respectez les licences compatibles avec votre usage** (en filtrant sur le champ `license` si nécessaire) :

| Source | Licence | Présence dans le dataset |
|---|---|---|
| **Wiktionnaire (Kaikki.org)** | `CC BY-SA 4.0` | Lexique, phrases parallèles d'exemples, monolingue |
| **Wikipédia (fr.wikipedia.org/wiki/Lingala)** | `CC BY-SA 4.0` | Lexique, grammaire, sections encyclopédiques |
| **LRSC (BantuLanguagesInitiative/LRSC)** | `CC BY 4.0` | Corpus monolingue, manifeste vocal ASR |
| **Peace Corps — Lingala Livre du formateur (1986)** | `Public Domain (U.S. Government Work)` | Dialogues Q/R nettoyés, phrases monolingues nettoyées |
| **OkapiAI Curated (`lexicon.py`, `basics.py`, `vocab.py`, `llm.py`)** | `OkapiAI Project` | Lexique Kinshasa courant, phrases & dialogues Gold |
| **Clips YouTube (`speech/clips_unverified_staging.jsonl`)** | `Third-party YouTube audio` | Staging interne uniquement (non inclus dans les splits d'entraînement) |

---

## Limites connues & pistes d'enrichissement

- **Audio LRSC local :** les métadonnées des {spc_s["lrsc_utterances"]:,} énoncés LRSC sont prêtes (`speech/lrsc_manifest.jsonl`), mais les fichiers `.wav` ne sont pas présents localement (`audio_exists_local: false`). Lancez `python tools/import_lrsc.py` pour télécharger l'audio.
- **Tonalité hétérogène :** le Wiktionnaire et Wikipédia marquent les tons (`mbɔ́tɛ`, `motéma`), alors que LRSC et Peace Corps utilisent l'orthographe courante sans tons. Le champ `has_tones` permet de filtrer selon la tâche.
- **Variété dialectale :** combinaison de lingala classique/standard (Wiktionnaire, Wikipédia) et de lingala parlé de Kinshasa/RDC (OkapiAI, Peace Corps, LRSC), distingués via le champ `register`.
"""


# ---------------------------------------------------------------------------
# Point d'entrée principal
# ---------------------------------------------------------------------------

def build_all(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    okapi = load_okapi_curated()

    # 1. Lexique
    lexicon_rows, kaikki_examples, kaikki_unparsed = build_lexicon(okapi)
    write_jsonl(out_dir / "lexicon" / "lexicon_ln_fr.jsonl", lexicon_rows)
    write_lexicon_csv(out_dir / "lexicon" / "lexicon_ln_fr.csv", lexicon_rows)

    # 2. Parallèle
    parallel_rows, parallel_rejected = build_parallel(okapi, lexicon_rows, kaikki_examples, kaikki_unparsed)
    write_jsonl(out_dir / "parallel" / "all.jsonl", parallel_rows)
    par_splits = {sp: [r for r in parallel_rows if r["split"] == sp] for sp in ("train", "validation", "test")}
    for sp, rows in par_splits.items():
        write_jsonl(out_dir / "parallel" / f"{sp}.jsonl", rows)
        write_jsonl(out_dir / "parallel" / f"nllb_{sp}.jsonl", make_nllb_pairs(rows))
    sentences_only = [r for r in parallel_rows if r["granularity"] in ("sentence", "expression")]
    write_jsonl(out_dir / "parallel" / "sentences_only.jsonl", sentences_only)

    # 3. Dialogues & SFT Chat (filtres Peace Corps initialisés sur le lexique et le parallèle)
    init_peace_corps_filters(lexicon_rows, parallel_rows)
    dialogue_rows, dialogue_rejected = build_dialogues(okapi)
    write_jsonl(out_dir / "dialogues" / "all.jsonl", dialogue_rows)
    dlg_splits = {sp: [r for r in dialogue_rows if r["split"] == sp] for sp in ("train", "validation", "test")}
    for sp, rows in dlg_splits.items():
        write_jsonl(out_dir / "dialogues" / f"{sp}.jsonl", rows)
    okapi_dlg = [{"lang": "ln", "message": r["question_ln"], "reponse": r["answer_ln"]} for r in dialogue_rows]
    write_jsonl(out_dir / "dialogues" / "okapi_dialogue.jsonl", okapi_dlg)
    write_jsonl(out_dir / "dialogues" / "chat_sft.jsonl", make_chat_sft(dialogue_rows))

    # 4. Monolingue & LRSC Manifest
    mono_rows, lrsc_manifest, pc_phrases_rejected = build_monolingual(parallel_rows, dialogue_rows)
    mono_splits = {sp: [r for r in mono_rows if r["split"] == sp] for sp in ("train", "validation", "test")}
    for sp, rows in mono_splits.items():
        write_jsonl(out_dir / "monolingual" / f"{sp}.jsonl", rows)
    corpus_txt_path = out_dir / "monolingual" / "corpus_ln.txt"
    corpus_txt_path.write_text("\n".join(r["lingala"] for r in mono_rows) + "\n", encoding="utf-8")

    # 5. Connaissances & Grammaire
    grammar_tables, encyc_sections = build_knowledge()
    write_jsonl(out_dir / "knowledge" / "grammar_tables.jsonl", grammar_tables)
    write_jsonl(out_dir / "knowledge" / "encyclopedia_sections.jsonl", encyc_sections)

    # 6. Voix / Speech
    write_jsonl(out_dir / "speech" / "lrsc_manifest.jsonl", lrsc_manifest)
    clips_staging = build_clips_staging()
    write_jsonl(out_dir / "speech" / "clips_unverified_staging.jsonl", clips_staging)

    # 7. Quarantaine (traçabilité complète)
    write_jsonl(out_dir / "quarantine" / "peace_corps_phrases_rejected.jsonl", pc_phrases_rejected)
    write_jsonl(out_dir / "quarantine" / "peace_corps_dialogues_rejected.jsonl", dialogue_rejected)
    write_jsonl(out_dir / "quarantine" / "kaikki_examples_unparsed.jsonl", parallel_rejected)

    # 8. QA automatisée
    qa = run_qa_checks(out_dir, lexicon_rows, parallel_rows, dialogue_rows, mono_rows, lrsc_manifest)
    (out_dir / "qa_report.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")

    # 9. Statistiques & empreintes SHA-256
    lrsc_hours = round(sum(r["duration_sec"] for r in lrsc_manifest) / 3600.0, 2)
    staging_hours = round(sum(r["duration_sec"] for r in clips_staging) / 3600.0, 2)

    stats: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "version": DATASET_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "qa_status": qa["overall_status"],
        "modules": {
            "lexicon": {
                "total_entries": len(lexicon_rows),
                "lemmas": sum(1 for r in lexicon_rows if not r["is_inflected_form"]),
                "inflected_forms": sum(1 for r in lexicon_rows if r["is_inflected_form"]),
                "with_tones": sum(1 for r in lexicon_rows if r["has_tones"]),
                "with_ipa": sum(1 for r in lexicon_rows if r["ipa"]),
                "with_forms": sum(1 for r in lexicon_rows if r["forms"]),
                "by_tier": dict(Counter(r["quality_tier"] for r in lexicon_rows)),
                "by_pos": dict(Counter(r["pos"] for r in lexicon_rows).most_common()),
            },
            "parallel": {
                "total_pairs": len(parallel_rows),
                "nllb_bidirectional_rows": len(parallel_rows) * 2,
                "sentences_and_expressions": len(sentences_only),
                "by_granularity": dict(Counter(r["granularity"] for r in parallel_rows)),
                "splits": {sp: len(rows) for sp, rows in par_splits.items()},
                "by_license": dict(Counter(r["license"] for r in parallel_rows)),
                "by_source": dict(Counter(r["source"] for r in parallel_rows).most_common()),
            },
            "dialogues": {
                "total_dialogues": len(dialogue_rows),
                "with_french_translation": sum(1 for r in dialogue_rows if r["answer_fr"]),
                "by_tier": dict(Counter(r["quality_tier"] for r in dialogue_rows)),
                "splits": {sp: len(rows) for sp, rows in dlg_splits.items()},
                "by_source": dict(Counter(r["source"] for r in dialogue_rows)),
            },
            "monolingual": {
                "total_sentences": len(mono_rows),
                "total_words": sum(r["word_count"] for r in mono_rows),
                "avg_words_per_sentence": round(sum(r["word_count"] for r in mono_rows) / max(len(mono_rows), 1), 2),
                "splits": {sp: len(rows) for sp, rows in mono_splits.items()},
                "by_source": dict(Counter(r["source"] for r in mono_rows)),
            },
            "knowledge": {
                "grammar_tables": len(grammar_tables),
                "grammar_rows": sum(t["row_count"] for t in grammar_tables),
                "encyclopedia_sections": len(encyc_sections),
                "encyclopedia_words": sum(s["word_count"] for s in encyc_sections),
            },
            "speech": {
                "lrsc_utterances": len(lrsc_manifest),
                "lrsc_speakers": len({r["speaker_id"] for r in lrsc_manifest if r.get("speaker_id")}),
                "lrsc_hours": lrsc_hours,
                "lrsc_audio_local": sum(1 for r in lrsc_manifest if r["audio_exists_local"]),
                "lrsc_splits": dict(Counter(r["split"] for r in lrsc_manifest)),
                "staging_clips": len(clips_staging),
                "staging_clips_audio_local": sum(1 for r in clips_staging if r["audio_exists_local"]),
                "staging_hours": staging_hours,
            },
        },
        "quarantine": {
            "peace_corps_phrases_rejected": len(pc_phrases_rejected),
            "peace_corps_phrases_reasons": dict(Counter(r["rejection_reason"] for r in pc_phrases_rejected).most_common(10)),
            "peace_corps_dialogues_rejected": len(dialogue_rejected),
            "peace_corps_dialogues_reasons": dict(Counter(r["rejection_reason"] for r in dialogue_rejected).most_common(10)),
            "kaikki_examples_unparsed": len(parallel_rejected),
        },
        "files": {},
    }

    # Dataset Card README.md
    readme_md = generate_dataset_card(stats, qa)
    (out_dir / "README.md").write_text(readme_md, encoding="utf-8")

    # Calcul des checksums SHA-256 de tous les fichiers produits
    files_meta = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "dataset_info.json":
            rel = p.relative_to(out_dir).as_posix()
            files_meta[rel] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    stats["files"] = files_meta
    (out_dir / "dataset_info.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Construit le dataset professionnel Lingala d'OkapiAI.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Dossier de sortie (défaut: dataset/lingala_pro)")
    args = ap.parse_args()

    stats = build_all(args.out)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if stats["qa_status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
