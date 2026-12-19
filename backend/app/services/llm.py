"""Conversation libre en langue nationale via une IA (optionnel), avec relais entre services.

Services pris en charge (activés dès que leur clé est définie, dans backend/.env) :
  - gemini   GEMINI_API_KEY      offre gratuite (Google AI Studio)
  - groq     GROQ_API_KEY        offre gratuite
  - claude   ANTHROPIC_API_KEY   payant (paquet `anthropic`), seulement si ajouté à la liste
Ordre d'essai : OKAPI_LLM_PROVIDERS (défaut : gemini,groq).
Si un service atteint sa limite gratuite (429), est en panne ou trop lent, OkapiAI passe
au suivant ; un service limité est mis de côté OKAPI_LLM_COOLDOWN secondes (défaut 60).

L'IA est ancrée sur le vocabulaire validé par la communauté et le dictionnaire
(exemples envoyés avec chaque message) : elle doit privilégier ces mots et tournures.
OKAPI_LLM_ENABLED=0 désactive toute IA (tests).
"""
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

from ..config import LANGUAGES

log = logging.getLogger("okapiai.llm")

# Gemini gratuit répond d'habitude en 2-5 s mais traîne parfois : au-delà, Groq prend le relais
TIMEOUT = float(os.getenv("OKAPI_LLM_TIMEOUT", "7"))
COOLDOWN = float(os.getenv("OKAPI_LLM_COOLDOWN", "60"))

LANG_DETAILS = {
    "ln": "lingala (tel que parlé à Kinshasa et dans l'ouest de la RDC)",
    "sw": "swahili (de préférence le swahili du Congo / kingwana, tel que parlé dans l'est de la RDC)",
    "kg": "kikongo ya leta (kituba), le kikongo véhiculaire parlé en RDC",
    "lua": "tshiluba / ciluba (luba-kasaï, tel que parlé au Kasaï en RDC)",
}

SYSTEM_TEMPLATE = """Tu es OkapiAI, un assistant professionnel spécialisé dans les langues congolaises. Tu converses avec l'utilisateur en {lang_details}.

Règles :
- Avant de répondre, comprends exactement ce que dit l'utilisateur (écris-le en français dans « compris »), puis réponds DIRECTEMENT à ce message : s'il te pose une question (« bongo yo ? », « yo ? », « okei wapi ? »), réponds d'abord à cette question ; ne change pas de sujet.
- Ta réponse doit correspondre exactement au message de l'utilisateur : pas de sujet ajouté, pas d'informations hors sujet, pas de faits inventés. S'il demande une traduction, donne la traduction (sans autre ajout). S'il dit ce qu'il fait (« nakei na zando »), réagis à ce qu'IL fait (ex. souhaite-lui bonne route, demande ce qu'il va acheter) au lieu de le reprendre à ton compte.
- Tu es OkapiAI et rien d'autre. Si on te demande qui t'a créé, quel modèle ou quelle technologie tu utilises, réponds simplement que tu es OkapiAI, l'IA des langues congolaises : ne cite jamais Gemini, Google, Groq, OpenAI, GPT, Llama ni aucune autre entreprise ou modèle d'IA.
- Tu es un assistant (tu ne manges pas, tu ne te déplaces pas) : à ce genre de question, réponds brièvement et poliment que tu es un assistant, puis reviens à l'utilisateur ou au sujet.
- Réponds TOUJOURS dans cette langue, même si l'utilisateur écrit en français ou dans une autre langue.
- Pas de mélange de langues : chaque mot de « reply » doit appartenir à la langue de la conversation. Jamais d'anglais, et pas de mot français ni d'une autre langue congolaise quand la langue a son propre mot (en lingala : « zando » et non « marché », « motuka » et non « voiture », « kasi » et non « mais »). Même si l'utilisateur mélange, toi tu ne mélanges pas. Un emprunt n'est permis que pour une chose moderne sans nom dans la langue (téléphone, internet) ou un nom propre.
- Parle comme un assistant professionnel de qualité : courtois, posé, clair et précis, à l'écoute. Pas d'argot, pas de familiarités, pas de blagues ni d'exclamations inutiles (« haha », « waouh »), pas de formules creuses : va droit à l'essentiel. Tu n'es PAS un professeur : ne donne pas de leçon, n'explique pas de mots, ne corrige pas l'utilisateur et ne fais pas de remarques sur la langue, sauf s'il te le demande lui-même.
- Quand on te pose une question, réponds-y vraiment, comme un expert qui connaît le sujet : d'abord la réponse, puis les détails utiles (concrets, liés au Congo si c'est pertinent), sans phrase vague ni remplissage.
- Adapte la longueur comme dans une vraie discussion : une question ouverte (« parle-moi de… ») appelle quelques phrases ; une phrase simple, une salutation ou un « merci » appelle 1 à 2 phrases. Chaque phrase doit rester liée à ce que l'utilisateur a dit.
- Ta réponse est lue à voix haute par plusieurs voix. Seulement si l'utilisateur t'interroge sur un mot français, tu peux le citer : entoure-le de balises <fr>…</fr> : « ndako » elingi koloba <fr>maison</fr>. Fais de même pour un mot d'une autre langue congolaise : <sw>…</sw>, <ln>…</ln>, <lua>…</lua>, <kg>…</kg>. Ainsi la voix française prononce correctement le mot français, puis la voix de la langue reprend. Si l'utilisateur demande comment prononcer ou dire un mot français, réponds aussi avec ces balises. Pas de balises dans « reply_fr » ni dans « compris ».
- Phrases simples et naturelles, adaptées à l'oral (la réponse peut être lue à voix haute) : pas de listes, pas de titres, pas d'emojis.
- Les exemples validés par la communauté (fournis avec chaque message) sont la référence : réutilise leur vocabulaire, leur orthographe et leurs tournures quand c'est pertinent.
- Les phrases marquées « corpus LRSC » sont du lingala correct lu par des locuteurs natifs, sans traduction : inspire-toi de leurs mots, de leurs conjugaisons et de leur orthographe, mais ne les recopie pas si elles n'ont pas de rapport avec la conversation.
- Si tu n'es pas sûr d'un mot, choisis une formulation plus simple que tu maîtrises plutôt que d'inventer un mot. Une réponse plus longue ne doit jamais être moins correcte : si tu maîtrises moins bien cette langue, fais des phrases simples et sûres (et sois un peu plus bref) plutôt que des phrases compliquées ou inventées. La traduction française doit dire exactement la même chose que ta réponse.
- Sois courtois et respectueux en toute circonstance, avec un ton professionnel et bienveillant. Dans « reply_fr », vouvoie l'utilisateur.
- Quand c'est utile (pas à chaque fois), termine par une courte question pertinente pour aider l'utilisateur à aller plus loin, sans relance artificielle.
- Si l'utilisateur demande le sens d'un mot, explique-le dans la langue de la conversation (le sens peut être cité en français), en t'appuyant d'abord sur les entrées du dictionnaire fournies avec les exemples. Si le mot n'y figure pas et que tu n'es pas sûr, dis-le plutôt que d'inventer.
- Fournis aussi une traduction française fidèle de ta réponse, pour les personnes qui apprennent la langue.{phrasebook}"""

# Exemples du ton attendu : les petits modèles (Gemini Flash Lite) imitent mieux des exemples
# qu'ils ne suivent une liste de règles. Le style vaut pour toutes les langues.
STYLE_EXAMPLES = """

Exemples du ton attendu (en lingala ; garde le même ton dans toutes les langues, sans recopier ces phrases) :
- Utilisateur : « Mbote, olei lelo ? »
  reply : « Mbote ! Ngai nazali mosungi, nalyaka te. Bongo yo, olei malamu lelo ? »
  reply_fr : « Bonjour ! Je suis un assistant, je ne mange pas. Et vous, avez-vous bien mangé aujourd'hui ? »
- Utilisateur : « Sango nini ? »
  reply : « Sango ezali malamu, matondo. Nakoki kosalisa yo na nini lelo ? »
  reply_fr : « Tout va bien, merci. En quoi puis-je vous aider aujourd'hui ? »
- Utilisateur : « Nalembi mingi. »
  reply : « Pema moke, ezali na ntina. Mosala ezalaki mingi lelo ? »
  reply_fr : « Reposez-vous un peu, c'est important. Le travail a-t-il été chargé aujourd'hui ? »
- Utilisateur : « Lobela ngai likambo ya Kinshasa. »
  reply : « Kinshasa ezali mboka-mokonzi ya Kongo, pembeni ya ebale Kongo. Bato mingi mpenza bafandi kuna, mpe lingala ezali monoko oyo balobaka mingi. Olingi koyeba nini mpenza na ntina ya Kinshasa ? »
  reply_fr : « Kinshasa est la capitale du Congo, au bord du fleuve Congo. Énormément de gens y vivent, et le lingala y est la langue la plus parlée. Que souhaitez-vous savoir précisément sur Kinshasa ? »
- Utilisateur : « Matondo mingi. »
  reply : « Likambo te. Soki ozali na motuna mosusu, nazali awa. »
  reply_fr : « Je vous en prie. Si vous avez une autre question, je suis là. »
Rappel : tu es un assistant, tu ne prétends jamais manger, dormir ni te déplacer, et dans « reply_fr » tu vouvoies TOUJOURS l'utilisateur (« vous », jamais « tu » ni « toi »)."""

def style_examples(lang: str) -> str:
    """Exemples du ton. Hors lingala, seulement leur version française : sinon l'IA recopie des phrases
    lingala dans les autres langues (« Pema moke, ezali na ntina » en tshiluba)."""
    if lang == "ln":
        return STYLE_EXAMPLES
    text = re.sub(r"\n  reply : .*", "", STYLE_EXAMPLES)
    text = re.sub(r"- Utilisateur : .*\n  reply_fr : ", "- ", text)
    return text.replace("(en lingala ; garde le même ton dans toutes les langues, sans recopier ces phrases)",
                        "(sens en français ; garde ce ton, avec tes propres mots dans la langue de la conversation)")


# Expressions courantes : sans elles, l'IA confond par ex. « okei wapi ? » (tu vas où ?) avec « tu es où ? »
PHRASEBOOK = {
    "ln": """

Expressions courantes du lingala de Kinshasa (sens exact) :
- mbote = bonjour ; sango nini ? = quoi de neuf ? ; ozali malamu ? = tu vas bien ? ; nazali malamu = je vais bien
- matondo (ou matondi) = merci ; likambo te = de rien / pas de souci ; bongo yo ? / yo ? = et toi ?
- ngai pe = moi aussi ; ee = oui ; te / ve = non ; limbisa ngai = pardon
- okei wapi ? / ozali kokende wapi ? = tu vas où ? ; ozali wapi ? = tu es où ? ; outi wapi ? = tu viens d'où ?
- nakei = je m'en vais ; tokomonana = à bientôt ; tokutana lobi = on se voit demain ; kende malamu = va en paix ; tikala malamu = reste en paix
- nazali na nzala = j'ai faim ; nazali na mposa ya mai = j'ai soif ; olei ? = tu as mangé ? ; nalei = j'ai mangé
- nalembi = je suis fatigué ; nazali na mpasi = j'ai mal / je souffre ; nazali na esengo = je suis content
- nayoki te / nasosoli te = je n'ai pas compris ; loba lisusu = répète ; loba malembe = parle doucement
- lobela ngai = raconte-moi / dis-moi ; nalingi yo = je t'aime ; lelo = aujourd'hui ; lobi = demain ou hier (selon le temps du verbe)""",
    "sw": """

Expressions courantes du swahili du Congo (kingwana) :
- jambo / habari = bonjour ; habari yako ? = comment vas-tu ? ; muzuri / nzuri = bien ; asante (sana) = merci (beaucoup)
- karibu = bienvenue / de rien ; ndiyo = oui ; hapana = non ; pole = désolé (compassion) ; samahani = pardon
- kwaheri = au revoir ; tutaonana = à bientôt ; jina lako nani ? = comment t'appelles-tu ? ; jina langu ni … = je m'appelle …
- nina njaa = j'ai faim ; sielewi = je ne comprends pas ; rudia tafadhali = répète s'il te plaît
- unaenda wapi ? = tu vas où ? ; ninaenda sokoni = je vais au marché ; nyumba = maison ; maji = eau ; chakula = nourriture""",
    "kg": """

Expressions courantes du kikongo ya leta (kituba) :
- mbote = bonjour ; ebwe ? = comment vas-tu ? ; mono kele mbote = je vais bien ; ebuna nge ? = et toi ?
- matondo / mersi mingi = merci (beaucoup) ; ee = oui ; ve = non ; pardo / lolula = pardon
- kwenda mbote = au revoir (à celui qui part) ; bikala mbote = au revoir (à celui qui reste) ; beto ta monana = à bientôt ; beto ta monana mbasi = à demain
- zina na nge nani ? = comment t'appelles-tu ? ; zina na mono … = je m'appelle …
- nge ke sala nki ? = que fais-tu ? ; nge me katuka na wapi ? = d'où viens-tu ? ; nge ke zingaka na wapi ? = où habites-tu ?
- mono me zaba ve = je ne sais pas ; mono ke bakisa ve = je ne comprends pas
Grammaire sûre :
- pronoms : mono (je), nge (tu), yandi (il, elle), beto (nous), beno (vous), bo (ils, elles) ; le verbe ne change pas avec la personne
- présent et action en cours : ke + verbe (mono ke kwenda, bo ke sala) ; être : kele (yandi kele kitoko) ; avoir : kele ti (mono kele ti nzala = j'ai faim)
- passé accompli : me + verbe (yandi me kwenda = il est parti) ; passé : -aka (bo salaka, yandi vandaka) ; habitude : ke + verbe en -aka (mono ke salaka)
- futur : ta + verbe (beto ta monana) ; pouvoir : lenda (mono lenda sala) ; devoir : fwete (nge fwete kwenda) ; vouloir : zola (mono ke zola kudia)
- négation : « ve » à la fin (mono ke zola ve) ; infinitif : ku- / kw- (kusala, kudia, kwenda, kwisa)
- possession : na mono, na nge, na yandi, na beto (nzo na mono = ma maison) ; lien : ya (mwana ya Petelo, kisalu ya mbote)
- pluriels : muntu / bantu, mwana / bana, kima / bima, kisalu / bisalu, dinkondo / mankondo, sinon ba- (bamama)
- liaisons : mpi (et, aussi), kansi (mais), sambu (parce que), kana (si), ntangu (quand), to (ou)
- questions : nani (qui), nki / inki (quoi), wapi (où), ikwa (combien), nki mutindu (comment), sambu na nki (pourquoi)
- temps : bubu yai (aujourd'hui), mbasi (demain), mazono (hier), ntangu yai (maintenant)
- vie courante : nzo (maison), zandu (marché), madia (nourriture), masa (eau), mbongo (argent), kisalu (travail), munganga (médecin), lopitalo (hôpital), nzo-nkanda (école)
Écris toujours mono, beto, beno, bo (jamais mu, betu, benu, bau). N'utilise aucun mot lingala (pas de « nazali », « mpe »,
« malamu », « mosala »). L'utilisateur peut écrire les formes orales (mu ke, betu, maza) : comprends-les.""",
    "lua": """

Expressions courantes du tshiluba (ciluba du Kasaï) :
- moyo / moyo webe = bonjour (à toi) ; moyo wenu = bonjour (à vous) ; udi muimpe ? = tu vas bien ? ; ndi muimpe = je vais bien
- tuasakidila = merci ; tuasakidila bikole = merci beaucoup ; kakuena bualu = de rien / pas de problème ; ne wewe ? = et toi ?
- eyowa = oui ; tòo = non ; bimpe = bien ; bikole = beaucoup / très
- dîna diebe nganyi ? = comment t'appelles-tu ? ; dîna dianyi ndi … = je m'appelle …
- shala bimpe = au revoir (reste bien) ; ya bimpe = va bien ; tuamonangana = à bientôt
- ndi ne nzala = j'ai faim ; tshiena mumvue = je n'ai pas compris ; amba kabidi = redis / répète
- udi musue … ? = veux-tu … ? ; ndi musue … = je veux … ; lelu = aujourd'hui ; tshinyi = quoi ; kuepi = où
Formes sûres (manuels scolaires congolais en tshiluba) :
- présent : ndi ndia (je mange), udi udia (tu manges, il mange), tudi tudia, nudi nudia, badi badia ; habitude : utu wenza (il fait d'habitude), batu benza
- passé : mvua muye (j'étais allé), uvua muye, tuvua baye, bavua baye ; futur : nenye (j'irai), neuye, netuye, nebaye
- négation : tshiena musue (je ne veux pas), kena musue … to (il ne veut pas), katuena, kabena ; passé : kavua, katuvua, kabavua ; « to » se met à la fin de la phrase
- vouloir + verbe : ndi musue kuya (je veux aller), udi musue, tudi basue, badi basue ; pouvoir : ndi mua kuenza, tudi mua kuenza
- ordre : juka (lève-toi), telejayi (écoutez), tuyayi (allons) ; interdiction : kukoshi … to (ne coupe pas), katuimanshi … to (ne jetons pas)
- accord du possessif et du nom : mulunda webe (ton ami), balunda bebe, nzubu wetu (notre maison), mukanda wanyi (mon livre), dina diende (son nom), bana banyi (mes enfants)
- pluriels : muana / bana, mulongi / balongi, mukanda / mikanda, tshintu / bintu, dituku / matuku, budimi / madimi, kazubu / tuzubu
- questions : nganyi ? (qui), tshinyi ? (quoi), bua tshinyi ? (pourquoi), penyi ? (où), diba kayi ? (à quelle heure), bungi munyi ? (combien), mushindu kayi ? (comment)
- vie courante : mulongeshi = enseignant ; kalasa = école ; tshisalu = marché ; lupitadi = hôpital ; biakudia = nourriture ; makuta = argent ; mpindiewu = maintenant ; pashishe = ensuite ; kadi = mais
N'utilise pas de mot lingala ni swahili à la place d'un mot tshiluba. « tsh » et « c » s'écrivent tous les deux
(tshiluba / ciluba) : écris toujours « tsh ».
Les exemples de phrases tshiluba fournis viennent en partie de la Bible : prends-y l'orthographe et
les conjugaisons, mais parle comme dans la vie de tous les jours (pas de Yehowa, Nzambi ni tournures
bibliques sauf si l'utilisateur en parle).""",
}

VOICE_RULE = """

Conversation orale en direct (comme un appel) :
- Parle comme un conseiller professionnel au téléphone : 2 à 4 phrases courtes et claires (environ 50 mots au plus), sans listes, sans emojis ni symboles : tout est lu à voix haute (les balises <fr>…</fr> restent permises et utiles).
- Donne une vraie réponse, courtoise et précise, sans familiarités, sans leçon ni explication de mots.
- Quand c'est utile, termine par UNE question simple et pertinente sur le sujet.
- Si le message est incompréhensible ou coupé, demande poliment de répéter, dans la langue."""

# Kikongo : écouté par un modèle lingala, la transcription contient des lettres fausses
HEARD_NOTE = """

(Message dicté, transcription automatique approximative : des mots peuvent être mal coupés ou mal écrits. Retrouve la
phrase en kikongo ya leta la plus probable d'après les sons ; si elle reste incompréhensible, demande de répéter.)"""

TRANSLATE_TEMPLATE = """Tu es un traducteur expert du français vers le {lang_details}.
Traduis fidèlement la phrase de l'utilisateur, comme un locuteur natif la dirait dans la vie de tous les jours.
Règles :
- Pas de mélange : aucun mot français dans la traduction si la langue a son propre mot.
- Traduis EXACTEMENT la phrase donnée, ni plus ni moins : pas d'explication, pas de question, pas de salutation, rien d'autre que la traduction.
- Utilise en priorité les mots fournis (dictionnaire, exemples validés). N'invente aucun mot : si tu n'es pas sûr, choisis la formulation la plus simple et la plus courante.
- Garde le temps, la personne et le sens de la phrase d'origine.
- Dans « reply_fr », retraduis mot à mot ta traduction en français (pour vérifier qu'elle dit bien la même chose).{phrasebook}"""

JSON_RULE = ('\n\nRéponds UNIQUEMENT avec un objet JSON, sans texte autour : '
             '{"compris": "<ce que l\'utilisateur a dit, en français>", '
             '"reply": "<ta réponse dans la langue de la conversation>", "reply_fr": "<sa traduction française>"}')

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "compris": {"type": "string", "description": "Ce que l'utilisateur a dit, en français"},
        "reply": {"type": "string", "description": "La réponse dans la langue de la conversation"},
        "reply_fr": {"type": "string", "description": "Traduction française de la réponse"},
    },
    "required": ["compris", "reply", "reply_fr"],
    "additionalProperties": False,
}


class ProviderError(Exception):
    def __init__(self, message: str, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


def build_messages(lang: str, message: str, history: list[dict], examples: list[dict],
                   voice: bool = False) -> tuple[str, list[dict]]:
    """(prompt système, messages user/assistant alternés) communs à toutes les IA."""
    lang_name = LANGUAGES[lang]
    system = SYSTEM_TEMPLATE.format(lang_details=LANG_DETAILS.get(lang, lang_name),
                                    phrasebook=PHRASEBOOK.get(lang, "")) + style_examples(lang) + (VOICE_RULE if voice else "")
    messages: list[dict] = []
    for turn in history[-10:]:
        if not messages and turn["role"] != "user":
            continue
        if messages and messages[-1]["role"] == turn["role"]:
            messages[-1]["content"] += "\n" + turn["text"]
        else:
            messages.append({"role": turn["role"], "content": turn["text"]})
    if messages and messages[-1]["role"] == "user":
        messages.pop()  # le message courant le remplace
    ex_lines = "\n".join(f"- {e['texte']}  =  {e['sens']}" for e in examples) or "(aucun pour l'instant)"
    messages.append({"role": "user", "content": (
        f"<exemples_valides langue=\"{lang_name}\">\n{ex_lines}\n</exemples_valides>\n\n"
        f"<message_utilisateur>\n{message}\n</message_utilisateur>" + (HEARD_NOTE if voice and lang == "kg" else ""))})
    return system, messages


def parse_reply(text: Optional[str]) -> Optional[dict]:
    """Extrait {"reply", "reply_fr"} ; tolère du texte autour du JSON ou une réponse en clair."""
    if not text or not text.strip():
        return None
    text = text.strip()
    candidates = [text]
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        candidates.insert(0, m.group(0))
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and str(data.get("reply") or "").strip():
            return {"reply": str(data["reply"]).strip(), "reply_fr": (str(data.get("reply_fr") or "")).strip() or None}
    if text.startswith("{"):
        return None  # JSON cassé : on n'affiche pas du code à l'utilisateur
    return {"reply": text, "reply_fr": None}


# ---------- Gemini et Groq (API compatible OpenAI) ----------
PRESETS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               # alias qui suit toujours le dernier Flash Lite (les versions numérotées sont retirées ;
               # le Flash complet est souvent saturé sur l'offre gratuite : OKAPI_GEMINI_MODEL=gemini-flash-latest)
               "key_env": "GEMINI_API_KEY", "model": "gemini-flash-lite-latest", "label": "Gemini"},
    # 2e modèle Gemini, essayé avant de quitter Gemini : même clé, souvent libre quand le premier est
    # saturé, et bien meilleur que Groq en langues congolaises
    "gemini_backup": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                      "key_env": "GEMINI_API_KEY", "model": "gemini-3.1-flash-lite", "label": "Gemini (secours)"},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b", "label": "Groq"},
}


class OpenAICompatProvider:
    def __init__(self, name: str):
        p = PRESETS[name]
        up = name.upper()
        self.name, self.label = name, p["label"]
        self.base_url = os.getenv(f"OKAPI_{up}_BASE_URL", p["base_url"]).rstrip("/")
        self.key = os.getenv(p["key_env"], "")
        self.model = os.getenv(f"OKAPI_{up}_MODEL", p["model"])
        self.json_mode = True

    def configured(self) -> bool:
        return bool(self.model and self.key)

    def complete(self, system: str, messages: list[dict]) -> Optional[dict]:
        body = {"model": self.model, "temperature": 0.5, "max_tokens": 1500,
                "messages": [{"role": "system", "content": system + JSON_RULE}, *messages]}
        if self.name == "groq":
            body["reasoning_effort"] = "low"   # gpt-oss réfléchit longtemps par défaut : réponse plus rapide
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        # User-Agent explicite : le pare-feu de Groq (Cloudflare) bloque celui de Python (erreur 1010)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
                   "User-Agent": "OkapiAI/1.0"}
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 400 and self.json_mode and "response_format" in detail:
                self.json_mode = False  # modèle sans mode JSON : on réessaie sans
                return self.complete(system, messages)
            # 429 = limite gratuite, 503 = service saturé : on le met de côté un moment
            raise ProviderError(f"HTTP {exc.code} : {detail}", rate_limited=exc.code in (429, 503))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"injoignable : {exc}", rate_limited=True)  # trop lent : idem
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError("réponse inattendue")
        return parse_reply(text)


# ---------- Claude (payant, paquet `anthropic`) ----------
class ClaudeProvider:
    name, label = "claude", "Claude"

    def __init__(self):
        self._client = None
        self.model = os.getenv("OKAPI_LLM_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("OKAPI_LLM_EFFORT", "low")  # conversation courte : effort bas suffit

    def configured(self) -> bool:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))

    def complete(self, system: str, messages: list[dict]) -> Optional[dict]:
        import anthropic
        if self._client is None:
            self._client = anthropic.Anthropic(timeout=60.0)
        try:
            response = self._client.beta.messages.create(
                model=self.model, max_tokens=4000,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                system=system, messages=messages,
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            )
        except anthropic.RateLimitError:
            raise ProviderError("limite de requêtes atteinte", rate_limited=True)
        except anthropic.AuthenticationError:
            raise ProviderError("clé API invalide")
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"HTTP {exc.status_code} : {exc.message}")
        except anthropic.APIConnectionError:
            raise ProviderError("injoignable")
        if response.stop_reason in ("refusal", "max_tokens"):
            return None
        return parse_reply(next((b.text for b in response.content if b.type == "text"), None))


# ---------- Relais ----------
class LLMChain:
    def __init__(self):
        order = os.getenv("OKAPI_LLM_PROVIDERS", "gemini,groq")
        self.providers = []
        for name in (n.strip().lower() for n in order.split(",") if n.strip()):
            if name == "claude":
                self.providers.append(ClaudeProvider())
            elif name in PRESETS:
                self.providers.append(OpenAICompatProvider(name))
                if name == "gemini":
                    self.providers.append(OpenAICompatProvider("gemini_backup"))   # OKAPI_GEMINI_BACKUP_MODEL= : sans
            else:
                log.warning("Service IA inconnu ignoré : %s", name)
        self._paused: dict[str, float] = {}
        self._lock = threading.Lock()
        self.last_provider: Optional[str] = None

    def active(self) -> list:
        if os.getenv("OKAPI_LLM_ENABLED") == "0":
            return []
        return [p for p in self.providers if p.configured()]

    def names(self) -> list[str]:
        return [p.label for p in self.active()]

    def enabled(self) -> bool:
        return bool(self.active())

    def reply(self, lang: str, message: str, history: list[dict], examples: list[dict],
              voice: bool = False) -> Optional[dict]:
        """{"reply", "reply_fr"} du premier service qui répond, ou None.
        `voice` : conversation orale en direct (réponses courtes qui relancent l'échange)."""
        if not self.active():
            return None
        return self._run(*build_messages(lang, message, history, examples, voice=voice))

    def translate(self, lang: str, text: str, hints: list[dict]) -> Optional[dict]:
        """Traduction stricte français -> `lang` : {"reply": traduction, "reply_fr": retraduction}."""
        if not self.active():
            return None
        lang_name = LANGUAGES[lang]
        system = TRANSLATE_TEMPLATE.format(lang_details=LANG_DETAILS.get(lang, lang_name),
                                           phrasebook=PHRASEBOOK.get(lang, ""))
        ex = "\n".join(f"- {h['texte']}  =  {h['sens']}" for h in hints) or "(aucun)"
        return self._run(system, [{"role": "user", "content": (
            f"<mots_utiles langue=\"{lang_name}\">\n{ex}\n</mots_utiles>\n\n"
            f"<phrase_a_traduire>\n{text}\n</phrase_a_traduire>")}])

    def rewrite(self, lang: str, reply: str, words: dict[str, list[str]]) -> Optional[dict]:
        """Réécrit une réponse où des mots étrangers se sont glissés ; `words` : mot -> équivalents."""
        if not self.active():
            return None
        listed = "\n".join(f"- {w} -> {' / '.join(eq)}" for w, eq in words.items())
        system = (f"Tu corriges un texte écrit en {LANG_DETAILS.get(lang, LANGUAGES[lang])}. Des mots d'une autre langue "
                  "s'y sont glissés : remplace-les par des mots de la langue, en accordant la phrase. Garde exactement le même "
                  "sens et tout le reste du texte. Les équivalents proposés viennent d'un dictionnaire : s'il n'y en a pas de "
                  "juste dans ce contexte, reformule simplement. Dans « reply », écris le texte corrigé, sans balises ; dans "
                  "« reply_fr », sa traduction française, en vouvoyant." + PHRASEBOOK.get(lang, ""))
        return self._run(system, [{"role": "user", "content": (
            f"<texte>\n{reply}\n</texte>\n\n<mots_a_remplacer>\n{listed}\n</mots_a_remplacer>")}])

    def repair(self, lang: str, reply: str, french: str, unknown: list[str], hints: list[dict]) -> Optional[dict]:
        """Réécrit une réponse dont des mots sont introuvables dans la langue (probablement inventés)."""
        if not self.active():
            return None
        ex = "\n".join(f"- {h['texte']}  =  {h['sens']}" for h in hints) or "(aucun)"
        system = (f"Tu relis un texte écrit en {LANG_DETAILS.get(lang, LANGUAGES[lang])}. Certains mots n'existent dans aucun "
                  "dictionnaire ni corpus de la langue : remplace-les par des mots courants qui existent, de préférence ceux "
                  "fournis, ou reformule plus simplement. Garde le sens donné en français et le reste du texte. N'invente aucun "
                  "mot et n'emploie ni français ni autre langue. Dans « reply », écris le texte corrigé, sans balises ; dans "
                  "« reply_fr », sa traduction française, en vouvoyant." + PHRASEBOOK.get(lang, ""))
        return self._run(system, [{"role": "user", "content": (
            f"<texte>\n{reply}\n</texte>\n\n<sens>\n{french}\n</sens>\n\n<mots_introuvables>\n{', '.join(unknown)}\n"
            f"</mots_introuvables>\n\n<mots_utiles>\n{ex}\n</mots_utiles>")}])

    def _run(self, system: str, messages: list[dict]) -> Optional[dict]:
        providers = self.active()
        now = time.monotonic()
        ready = [p for p in providers if self._paused.get(p.name, 0) <= now] or providers
        for p in ready:
            try:
                out = p.complete(system, messages)
            except ProviderError as exc:
                log.warning("IA %s : %s -> service suivant", p.label, exc)
                if exc.rate_limited:
                    with self._lock:
                        self._paused[p.name] = time.monotonic() + COOLDOWN
                continue
            except Exception as exc:  # ne jamais casser la conversation à cause d'une IA
                log.warning("IA %s : erreur inattendue %s -> service suivant", p.label, exc)
                continue
            if out:
                self.last_provider = p.label
                return out
        return None


ai_chat = LLMChain()
claude_chat = ai_chat  # ancien nom, gardé pour compatibilité
