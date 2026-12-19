"""Reconnaissance vocale d'OkapiAI sur un GPU Kaggle gratuit, annoncée automatiquement à OkapiAI.

À coller dans une cellule d'un notebook Kaggle (Settings : Accelerator = GPU T4, Internet = on),
puis « Run ». Le notebook :
  1. télécharge le serveur tools/asr_space/app.py (branche dev du dépôt) ;
  2. le lance sur le GPU (MMS lin/swh/fra + Whisper tshiluba) ;
  3. ouvre un tunnel Cloudflare gratuit (adresse https://….trycloudflare.com) ;
  4. annonce cette adresse à OkapiAI (POST /api/voice/asr-register), puis la ré-annonce
     toutes les 10 minutes tant que la cellule tourne (une session dure au plus 12 h).

Deux valeurs sont nécessaires, en secrets Kaggle (Add-ons -> Secrets) ou en clair ci-dessous :
  OKAPI_URL        adresse publique d'OkapiAI (par ex. le domaine ngrok)
  OKAPI_ASR_TOKEN  le même secret que dans backend/.env
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

OKAPI_URL = ""        # ou secret Kaggle OKAPI_URL
OKAPI_ASR_TOKEN = ""  # ou secret Kaggle OKAPI_ASR_TOKEN
BRANCH = "dev"
APP_URL = f"https://raw.githubusercontent.com/PascalMTK/OkapiAI/{BRANCH}/tools/asr_space/app.py"
CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
PORT = 7860


def secret(name: str, value: str) -> str:
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.getenv(name, "")


okapi_url = secret("OKAPI_URL", OKAPI_URL).rstrip("/")
token = secret("OKAPI_ASR_TOKEN", OKAPI_ASR_TOKEN)
if not okapi_url or not token:
    sys.exit("OKAPI_URL et OKAPI_ASR_TOKEN sont nécessaires (secrets Kaggle ou valeurs en haut du script).")

print("1/6 Arrêt de l'ancien serveur…", flush=True)
# 0. Cellule relancée : l'ancien serveur et l'ancien tunnel tournent encore et bloqueraient le port
subprocess.run(["pkill", "-f", f"uvicorn app:app --host 127.0.0.1 --port {PORT}"], check=False)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
time.sleep(2)

# 1. Serveur et dépendances (torch et transformers sont déjà présents sur Kaggle)
print("2/6 Installation du serveur web…", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn"], check=True)
# Voix lingala (Coqui TTS) : en cas d'échec, le serveur garde la voix MMS de secours (mais on affiche l'erreur)
import importlib.util
if importlib.util.find_spec("TTS") is not None:   # déjà installé dans cette session : on gagne plusieurs minutes
    coqui_res = subprocess.CompletedProcess([], 0)
else:
    print("3/6 Installation de la voix lingala (coqui-tts, 2 à 5 min)…", flush=True)
    try:
        coqui_res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "coqui-tts"], check=False, timeout=900)
    except subprocess.TimeoutExpired:
        coqui_res = subprocess.CompletedProcess([], -1)
if coqui_res.returncode == 0:
    print("coqui-tts installé (voix lingala OpenBible activée).", flush=True)
else:
    print(f"Attention : installation de coqui-tts échouée (code {coqui_res.returncode}) -> voix MMS de secours.", flush=True)
print("4/6 Téléchargement du serveur et du tunnel…", flush=True)
urllib.request.urlretrieve(APP_URL, "app.py")
urllib.request.urlretrieve(CLOUDFLARED, "cloudflared")
os.chmod("cloudflared", 0o755)

# 2. Serveur de reconnaissance (charge les modèles en arrière-plan au démarrage)
env = {**os.environ, "OKAPI_ASR_TOKEN": token}
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(PORT)],
                          env=env, stdout=open("server.log", "w"), stderr=subprocess.STDOUT)

# 3. Tunnel Cloudflare : son adresse publique s'affiche dans ses journaux
tunnel = subprocess.Popen(["./cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
import threading
found = threading.Event()
public = None


def _read_tunnel() -> None:
    # Lit les journaux du tunnel jusqu'au bout : un tuyau jamais vidé finit par se remplir
    # et bloque cloudflared au bout de quelques heures (le tunnel ne répond plus)
    global public
    for line in tunnel.stdout:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m and public is None:
            public = m.group(0)
            found.set()
    found.set()


threading.Thread(target=_read_tunnel, daemon=True).start()
found.wait(120)
if not public:
    sys.exit("Le tunnel Cloudflare n'a pas donné d'adresse : relancez la cellule.")
print("Adresse du serveur :", public, flush=True)


def get(url: str, timeout: int = 10) -> str:
    req = urllib.request.Request(url, headers={"X-Okapi-Token": token})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read().decode("utf-8")


print("5/6 Chargement des modèles dans le GPU (5 à 10 min au premier lancement)…", flush=True)
# Attendre que TOUS les modèles (ASR + voix Coqui/MMS) soient chargés
health_info = {}
for i in range(240):
    if i and i % 12 == 0:
        print(f"   … toujours en chargement ({i // 12} min)", flush=True)
    if server.poll() is not None:
        print("Le serveur s'est arrêté pendant le chargement. Fin de server.log :", flush=True)
        print(open("server.log", encoding="utf-8", errors="replace").read()[-3000:], flush=True)
        break
    try:
        health_info = json.loads(get(f"http://127.0.0.1:{PORT}/health"))
        if health_info.get("loaded"):
            break
    except Exception:
        pass
    time.sleep(5)
print("6/6 Prêt.", flush=True)
print("Modèles :", json.dumps(health_info, ensure_ascii=False), flush=True)
print("Voix lingala active :", health_info.get("ln_voice"), flush=True)
if health_info.get("ln_error"):
    print("Voix lingala OpenBible en échec :", health_info["ln_error"], flush=True)
    print("(détails complets : !grep -n -A15 Coqui server.log)", flush=True)


def announce() -> None:
    data = urllib.parse.urlencode({"url": public}).encode()
    req = urllib.request.Request(f"{okapi_url}/api/voice/asr-register", data=data, method="POST",
                                 headers={"X-Okapi-Token": token, "ngrok-skip-browser-warning": "1",
                                          "User-Agent": "okapi-asr-kaggle"})
    with urllib.request.urlopen(req, timeout=60) as res:
        print(time.strftime("%H:%M"), "annoncé à OkapiAI :", res.read().decode("utf-8")[:200], flush=True)


# 4. Annonce, puis ré-annonce régulière (OkapiAI redémarré, coupure réseau…)
while server.poll() is None and tunnel.poll() is None:
    try:
        announce()
    except Exception as exc:
        print(time.strftime("%H:%M"), "annonce impossible :", exc, flush=True)
    time.sleep(600)
print("Le serveur ou le tunnel s'est arrêté : relancez la cellule.", flush=True)
