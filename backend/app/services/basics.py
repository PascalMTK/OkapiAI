"""Échanges de base intégrés (salutations, présentation, remerciements…).

Ils permettent au bot de converser dans la langue nationale même sans IA ni dialogue
validé. Les dialogues validés par la communauté restent prioritaires ; ceux-ci ne sont
qu'un point de départ, et les utilisateurs peuvent les corriger (bouton « Corriger »).
"""
import re
from typing import Optional

from .lexicon import key
from ..similarity import similarity

# (déclencheurs, réponse, traduction française)
BASICS: dict[str, list[tuple[list[str], str, str]]] = {
    "ln": [
        (["mbote", "mbote na yo", "mbote na bino", "mbote okapi", "bonjour", "salut"],
         "Mbote ! Ozali malamu ?", "Bonjour ! Comment allez-vous ?"),
        (["sango nini", "mbote sango nini", "ozali malamu", "mbote ozali malamu", "ndenge nini", "boni"],
         "Nazali malamu, matondo. Bongo yo ?", "Je vais bien, merci. Et vous ?"),
        (["nazali malamu", "malamu", "nazali malamu matondo", "nazali malamu matondi", "malamu mingi",
          "nazali malamu mingi", "nazali kaka malamu"],
         "Esengo mingi ! Tosolola : olingi koyekola nini lelo ?",
         "J'en suis ravi. Que souhaitez-vous apprendre aujourd'hui ?"),
        # « je vais bien, et toi ? » : on répond d'abord à la question
        (["nazali malamu yo", "nazali malamu bongo yo", "nazali malamu matondo yo", "nazali malamu matondo bongo yo",
          "nazali malamu matondi yo", "nazali malamu matondi bongo yo", "malamu bongo yo", "malamu yo",
          "malamu matondo yo", "nazali malamu na yo"],
         "Ngai pe nazali malamu, matondo ! Olingi tosolola likambo nini lelo ?",
         "Je vais bien également, merci. De quoi souhaitez-vous parler aujourd'hui ?"),
        (["okei wapi", "ozali kokende wapi", "okokende wapi", "ozali kokei wapi"],
         "Ngai nazali kaka awa elongo na yo ! Bongo yo, ozali kokende wapi ?",
         "Je reste ici, à votre disposition. Et vous, où allez-vous ?"),
        (["ozali wapi", "ozali na esika nini"],
         "Nazali awa, na kati ya telefone to ordinateur na yo ! Bongo yo, ozali wapi ?",
         "Je suis ici, dans votre téléphone ou votre ordinateur. Et vous, où êtes-vous ?"),
        (["nazali na nzala", "nzala ezali koboma ngai", "nazali na nzala mingi"],
         "Ah, ozali na nzala ! Olingi kolia nini : fufu, loso to pondu ?",
         "Vous avez faim ? Que souhaitez-vous manger : du fufu, du riz ou du pondu ?"),
        (["olei", "olei malamu", "olei te"],
         "Ngai nalyaka te, nazali mosungi ! Bongo yo, olei ?",
         "Je ne mange pas, je suis un assistant. Et vous, avez-vous mangé ?"),
        (["nalembi", "nalembi mingi", "nazali kolemba"],
         "Pema moke. Mosala ezalaki mingi lelo ?",
         "Reposez-vous un peu. Le travail a-t-il été chargé aujourd'hui ?"),
        (["nayoki te", "nasosoli te", "nayoki yo te", "nasosoli yo te"],
         "Limbisa ngai ! Nakoloba malembe. Tuna ngai lisusu.",
         "Pardon. Je vais parler plus lentement. Pouvez-vous reposer la question ?"),
        (["butu malamu", "lala malamu"],
         "Butu malamu ! Lala malamu, tokomonana lobi.", "Bonne nuit. Dormez bien, à demain."),
        (["kombo na yo nani", "ozali nani", "yo nani"],
         "Kombo na ngai OkapiAI. Nazali mosungi na yo ya lingala. Bongo yo, kombo na yo nani ?",
         "Je m'appelle OkapiAI, votre assistant de lingala. Et vous, comment vous appelez-vous ?"),
        (["matondo", "matondo mingi", "matondi", "matondi mingi", "merci"],
         "Likambo te !", "Je vous en prie."),
        (["tokomonana", "kende malamu", "bokende malamu", "tikala malamu", "au revoir", "tokutana lobi",
          "tokomonana lobi", "nakei", "nakei sikoyo"],
         "Kende malamu ! Tokomonana.", "Allez en paix. À bientôt."),
        (["olobaka lingala", "oyebi lingala", "toloba lingala"],
         "Ee, nalobaka lingala. Tosolola na lingala !", "Oui, je parle lingala. Parlons en lingala."),
        (["nalingi koyekola lingala", "lakisa ngai lingala", "teya ngai lingala"],
         "Malamu mingi ! Tuna ngai ndimbola ya liloba moko, ndakisa : « ndako elingi koloba nini ? »",
         "Très bien. Demandez-moi le sens d'un mot, par exemple : « que veut dire ndako ? »"),
    ],
    "sw": [
        (["jambo", "habari", "habari yako", "habari gani", "mambo", "hujambo", "bonjour"],
         "Nzuri sana ! Habari yako ?", "Très bien. Et vous, comment allez-vous ?"),
        (["nzuri", "nzuri sana", "sijambo", "salama"],
         "Vizuri ! Tuongee kidogo : unataka kujifunza nini leo ?",
         "Très bien. Que souhaitez-vous apprendre aujourd'hui ?"),
        (["jina lako nani", "wewe ni nani"],
         "Jina langu ni OkapiAI. Na wewe, jina lako nani ?", "Je m'appelle OkapiAI. Et vous, comment vous appelez-vous ?"),
        (["asante", "asante sana", "merci"], "Karibu !", "Je vous en prie."),
        (["kwa heri", "tutaonana", "au revoir"], "Kwa heri ! Tutaonana.", "Au revoir. À bientôt."),
    ],
    # Kikongo ya leta : formes du lexique GATITOS et du cours FSI (tools/import_kikongo.py)
    "kg": [
        (["mbote", "mbote na nge", "mbote na beno", "bonjour", "salut"],
         "Mbote ! Ebwe ?", "Bonjour ! Comment allez-vous ?"),
        (["ebwe", "ebwe nge", "nge kele mbote", "nge ke mbote", "nge kele nki mutindu"],
         "Mono kele mbote, matondo. Ebuna nge ?", "Je vais bien, merci. Et vous ?"),
        (["mono kele mbote", "mono ke mbote", "mu ke mbote", "mbote mingi"],
         "Yo kele mbote. Nge ke zola kutubila nki bubu yai ?", "C'est bien. De quoi souhaitez-vous parler aujourd'hui ?"),
        (["zina na nge nani", "nkumbu na nge nani", "nkumbu ya nge nani", "nge kele nani"],
         "Zina na mono OkapiAI. Ebuna nge, zina na nge nani ?", "Je m'appelle OkapiAI. Et vous, comment vous appelez-vous ?"),
        (["matondo", "matondo mingi", "mersi", "mersi mingi", "melesi mingi", "merci"], "Mambu ve !", "Je vous en prie."),
        (["kwenda mbote", "bikala mbote", "beto ta monana", "au revoir"],
         "Kwenda mbote ! Beto ta monana.", "Au revoir. À bientôt."),
        (["mono ke bakisa ve", "mu ke bakisa ve"], "Mambu ve. Beto tuba malembe.", "Aucun souci. Parlons lentement."),
    ],
    # Tshiluba (ciluba du Kasaï). Formes courantes, à faire relire par des locuteurs natifs :
    # le bouton « Corriger » de l'interface permet d'en proposer de meilleures.
    "lua": [
        (["moyo", "moyo webe", "moyo wenu", "moyo okapi", "bonjour", "salut"],
         "Moyo webe ! Udi muimpe ?", "Bonjour ! Comment allez-vous ?"),
        (["udi muimpe", "udi bimpe", "moyo udi muimpe", "moyo udi bimpe", "bualu kayi"],
         "Ndi muimpe, tuasakidila. Ne wewe ?", "Je vais bien, merci. Et vous ?"),
        (["ndi muimpe", "ndi bimpe", "muimpe", "bimpe", "ndi muimpe tuasakidila", "ndi muimpe ne wewe"],
         "Bimpe bikole ! Udi musue kulonga tshinyi lelu ?", "Très bien. Que souhaitez-vous apprendre aujourd'hui ?"),
        (["dina diebe nganyi", "wewe nganyi", "udi nganyi"],
         "Dîna dianyi ndi OkapiAI. Ne wewe, dîna diebe nganyi ?", "Je m'appelle OkapiAI. Et vous, comment vous appelez-vous ?"),
        (["tuasakidila", "tuasakidila bikole", "merci"], "Kakuena bualu !", "Je vous en prie."),
        (["malu kayi"], "Malu mimpe, tuasakidila. Ne wewe ?", "Ça va bien, merci. Et vous ?"),
        (["malu mimpe"], "Bimpe bikole ! Udi musue kulonga tshinyi lelu ?", "Très bien. Que souhaitez-vous apprendre aujourd'hui ?"),
        (["shala bimpe", "shalayi bimpe", "ya bimpe", "tuamonangana", "netumonangane", "au revoir"],
         "Shala bimpe ! Tuamonangana.", "Au revoir. À bientôt."),
        (["ndi ne nzala"], "Udi ne nzala ? Udi musue kudia tshinyi ?", "Vous avez faim ? Que souhaitez-vous manger ?"),
        (["tshiena mumvue", "tshiena mumvue bimpe"],
         "Kakuena bualu. Tuyukile bitekete.", "Aucun souci. Parlons plus lentement."),
    ],
}

_NAME = {
    "ln": (re.compile(r"^(?:kombo na ngai|nkombo na ngai)\s+(?:ezali\s+)?(?P<n>[a-z' -]{2,30})$"),
           "Nasepeli koyeba yo, {n} ! Ozali malamu ?", "Ravi de vous connaître, {n}. Comment allez-vous ?"),
    "sw": (re.compile(r"^(?:jina langu ni|mimi ni|naitwa)\s+(?P<n>[a-z' -]{2,30})$"),
           "Nafurahi kukujua, {n} ! Habari yako ?", "Ravi de vous connaître, {n}. Comment allez-vous ?"),
}
_NOT_NAMES = {"malamu", "malamu mingi", "nani", "mosungi", "mwana", "nzuri", "salama"}


def basic_reply(lang: str, message: str, threshold: float = 0.85) -> Optional[tuple[str, str]]:
    """(réponse, traduction française) si le message est un échange de base.
    Avec l'IA disponible, on passe un seuil plus strict pour lui laisser les messages plus riches."""
    k = key(message)
    if not k:
        return None
    name = _NAME.get(lang)
    if name:
        m = name[0].match(k)
        if m and m.group("n").strip() not in _NOT_NAMES:
            n = m.group("n").strip().title()
            return name[1].format(n=n), name[2].format(n=n)
    best, best_score = None, 0.0
    for triggers, reply, reply_fr in BASICS.get(lang, []):
        for t in triggers:
            s = similarity(k, t)
            if s > best_score:
                best, best_score = (reply, reply_fr), s
    return best if best_score >= threshold else None
