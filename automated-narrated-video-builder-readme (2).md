# Générateur Automatisé de Vidéos Narrées

Un outil CLI en Python qui transforme un script texte, une vidéo d'arrière-plan, une image de superposition et un logo en une vidéo courte narrée (9:16 ou 16:9) avec sous-titres en un seul passage FFmpeg.

> **Note sur le développement :** Projet personnel d'automatisation réalisé avec l'aide de l'IA, puis testé et configuré pour mon propre usage. Mon orientation principale reste le développement web full-stack ; ce dépôt est partagé comme une expérimentation pratique plutôt que comme une démonstration de maîtrise avancée de Python ou de FFmpeg.

## Fonctionnalités

* Lit les entrées depuis un fichier de configuration `job.txt` (ou `1.txt`) et vérifie le format portrait (`S` / 9:16) ou paysage (`N` / 16:9).
* Génère la narration via `edge-tts` et la décode en PCM WAV afin de garder une chronologie unique.
* Réaligne éventuellement les mots en local avec Whisper (`faster-whisper`, `stable-ts` ou `openai-whisper`), avec repli sur les bornes TTS calibrées sur le silence.
* Prend en charge le marqueur `§` dans le script pour définir le moment où l'image centrale disparaît et où les sous-titres démarrent.
* Génère des cartes de sous-titres (1 à 3 mots) avec Pillow, les regroupe en planches PNG (atlas), cale les fenêtres sur une grille FPS constante et compose le rendu via FFmpeg.
* Exporte éventuellement la fin inutilisée de la vidéo d'arrière-plan après la narration (attention : le fichier d'origine est remplacé lorsque la durée restante dépasse `TAIL_MIN_SECONDS`).

## Prérequis

* Python 3.8+
* `ffmpeg`, `ffprobe` et `ffplay` accessibles dans le `PATH`
* Dépendances Python :

```bash
pip install edge-tts pillow pyautogui
```

Backend optionnel pour l'alignement des mots (recommandé pour une meilleure synchronisation) :

```bash
pip install faster-whisper
```

## Exemple de fichier de configuration (`job.txt`)

```text
format: S
gender: f
text: script.txt
background: bg.mp4
overlay: cover.png
logo: logo.png
output_dir: out
whisper: true
mix_bg_audio: false
keep_temp: false
```

## Utilisation

```bash
python build_narrated_video.py job.txt
```

Options utiles :

* `--no-whisper` — ignorer le réalignement Whisper et utiliser les bornes TTS calibrées
* `--no-pause` — quitter immédiatement sans attendre la touche Entrée
* `-v` / `--verbose` — activer les logs de débogage

Variables d'environnement optionnelles :

* `CAPTION_FONT` — chemin vers un fichier de police `.ttf`
* `WHISPER_MODEL` — `tiny`, `base`, `small`, `medium` ou `large-v3` (par défaut : `base`)