---
title: OkapiAI ASR
emoji: 🎙️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# OkapiAI — reconnaissance vocale en ligne

Serveur de reconnaissance vocale d'OkapiAI (lingala, swahili, français avec Meta MMS ;
tshiluba avec `abdouaziiz/tshiluba`). Il évite d'installer PyTorch et ~5 Go de modèles
sur la machine qui fait tourner OkapiAI.

## Déploiement

1. Créer un Space **Docker** sur Hugging Face et y envoyer le contenu de ce dossier.
2. Dans *Settings → Variables and secrets*, ajouter le secret `OKAPI_ASR_TOKEN`
   (une longue valeur aléatoire).
3. Dans `backend/.env` d'OkapiAI :

   ```
   OKAPI_ASR_URL=https://<utilisateur>-<space>.hf.space
   OKAPI_ASR_TOKEN=<la même valeur>
   ```

## API

| Méthode | Chemin | Corps | Réponse |
|---|---|---|---|
| `GET` | `/health` | — | `{"langs": [...], "loaded": true}` |
| `POST` | `/transcribe?lang=ln` | PCM int16 mono 16 kHz | `{"text": "...", "conf": 0.87}` |

Les deux routes exigent l'en-tête `X-Okapi-Token` quand le secret est défini.

Un Space gratuit s'endort après une période sans visite : la première phrase après un
réveil attend la fin du chargement des modèles (une à deux minutes).
