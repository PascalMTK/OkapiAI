"""Formes françaises -> formes du dictionnaire : « mangeons » -> manger, « belles » -> belle / beau.

Petites règles sans dépendance : chaque candidat est ensuite vérifié dans le dictionnaire de la
langue, donc une forme inventée (« tabler » pour « table ») est sans conséquence si elle n'y est pas.
"""
from .lexicon import key

# verbes très courants dont le radical change
_IRREGULAR = {
    "etre": "suis es est sommes etes sont etais etait etions etiez etaient ete sera serai serons seront soit",
    "avoir": "ai as a avons avez ont avais avait avions aviez avaient eu aura aurai aurons auront ait",
    "aller": "vais vas va allons allez vont allais allait allions allaient alle allee ira irai irons iront aille",
    "faire": "fais fait faisons faites font faisais faisait faisaient fera ferai ferons feront fasse",
    "vouloir": "veux veut voulons voulez veulent voulais voulait voulaient voulu voudrais voudrait veuille",
    "pouvoir": "peux peut pouvons pouvez peuvent pouvais pouvait pouvaient pu pourrai pourra pourrait puisse",
    "devoir": "dois doit devons devez doivent devais devait devaient du devra devrais devrait",
    "savoir": "sais sait savons savez savent savais savait savaient su saura sache",
    "venir": "viens vient venons venez viennent venais venait venaient venu venue venus viendra viendrai",
    "voir": "vois voit voyons voyez voient voyais voyait voyaient vu vue vus verra verrai",
    "dire": "dis dit disons dites disent disais disait disaient dira dirai dise",
    "boire": "bois boit buvons buvez boivent buvais buvait bu boira",
    "prendre": "prends prend prenons prenez prennent prenais prenait pris prise prendra",
    "comprendre": "comprends comprend comprenons comprenez comprennent compris comprendra",
    "apprendre": "apprends apprend apprenons apprenez apprennent appris apprendra",
    "connaitre": "connais connait connaissons connaissez connaissent connu connaissait",
    "dormir": "dors dort dormons dormez dorment dormi dormait dormira",
    "partir": "pars part partons partez partent parti partie partira partait",
    "sortir": "sors sort sortons sortez sortent sorti sortie sortira",
    "lire": "lis lit lisons lisez lisent lu lira lisait",
    "ecrire": "ecris ecrit ecrivons ecrivez ecrivent ecrira ecrivait",
    "mettre": "mets met mettons mettez mettent mis mise mettra",
    "vendre": "vends vend vendons vendez vendent vendu vendra",
    "entendre": "entends entend entendons entendez entendent entendu",
    "attendre": "attends attend attendons attendez attendent attendu attendra",
    "repondre": "reponds repond repondons repondez repondent repondu",
    "mourir": "meurs meurt mourons mourez meurent mort morte mourra",
    "tenir": "tiens tient tenons tenez tiennent tenu",
    "croire": "crois croit croyons croyez croient cru",
    "recevoir": "recois recoit recevons recevez recoivent recu",
    "vivre": "vis vit vivons vivez vivent vecu vivra",
    "courir": "cours court courons courez courent couru courra",
    "ouvrir": "ouvre ouvres ouvrons ouvrez ouvrent ouvert",
    "acheter": "achete achetes achetent", "appeler": "appelle appelles appellent", "jeter": "jette jettent",
    "oeil": "yeux", "beau": "belle bel belles beaux", "nouveau": "nouvelle nouvel nouvelles nouveaux",
    "vieux": "vieille vieil vieilles", "blanc": "blanche blanches", "long": "longue longues", "bon": "bonne bonnes",
}
_FORM_OF = {f: lemma for lemma, forms in _IRREGULAR.items() for f in forms.split()}

# terminaison conjuguée -> terminaisons possibles de l'infinitif
_ENDINGS = [("eraient", ["er"]), ("erions", ["er"]), ("eront", ["er"]), ("erons", ["er"]), ("erait", ["er"]),
            ("erais", ["er"]), ("erez", ["er"]), ("erai", ["er"]), ("eras", ["er"]), ("era", ["er"]),
            ("issons", ["ir"]), ("issez", ["ir"]), ("issent", ["ir"]), ("issait", ["ir"]),
            ("aient", ["er", "re", "ir"]), ("ions", ["er", "re"]), ("iez", ["er", "re"]),
            ("ant", ["er", "re", "ir"]), ("ais", ["er", "re", "ir"]), ("ait", ["er", "re", "ir"]),
            ("ees", ["er"]), ("ons", ["er", "re", "ir"]), ("ent", ["er", "re", "ir"]), ("ez", ["er", "re", "ir"]),
            ("es", ["er"]), ("ee", ["er"]), ("e", ["er"]), ("is", ["ir"]), ("it", ["ir"]), ("i", ["ir"])]


def candidates(word: str) -> list[str]:
    """Formes à chercher dans un dictionnaire français -> langue, de la plus sûre à la moins sûre."""
    w = key(word)
    out = [w]

    def add(x):
        if len(x) > 2 and x not in out:
            out.append(x)

    if w in _FORM_OF:
        add(_FORM_OF[w])
    # pluriels et féminins
    if w.endswith("aux"):
        add(w[:-3] + "al")
    if w.endswith(("s", "x")) and len(w) > 3:
        add(w[:-1])
    for fem, masc in (("euse", "eur"), ("euse", "eux"), ("trice", "teur"), ("ere", "er"), ("ive", "if"), ("ienne", "ien")):
        for suffix in (fem, fem + "s"):
            if w.endswith(suffix):
                add(w[: -len(suffix)] + masc)
    # verbes
    for end, infs in _ENDINGS:
        stem = w[: -len(end)]
        if w.endswith(end) and len(stem) >= 2:
            for inf in infs:
                add(stem + inf)
                if inf == "er" and stem.endswith("e") and end.startswith(("a", "o")):
                    add(stem[:-1] + "er")                # mangeons, nageait
    if w.endswith("e") and len(w) > 4:
        add(w[:-1])                                       # grande -> grand
    if w.endswith("es") and len(w) > 5:
        add(w[:-2])
    return out
