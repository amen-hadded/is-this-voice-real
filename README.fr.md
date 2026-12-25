<p align="right"><a href="README.md">English</a> | Français</p>

# Cette voix est-elle réelle ?

**On vous appelle avec une voix que vous connaissez. Une vidéo fait dire à quelqu'un une chose surprenante. Voice check écoute et vous dit, pendant que la voix parle encore, si c'est une personne ou une IA.**

Tout se passe sur votre ordinateur, votre son n'est envoyé nulle part, et l'application peut apprendre une nouvelle voix d'IA sur le moment.

[![Tests](https://github.com/amen-hadded/is-this-voice-real/actions/workflows/tests.yml/badge.svg)](https://github.com/amen-hadded/is-this-voice-real/actions/workflows/tests.yml)
[![Python 3.10 ou plus](https://img.shields.io/badge/python-3.10%2B-0a6557)](https://www.python.org/)
[![Windows, Linux, macOS](https://img.shields.io/badge/Windows%2C_Linux%2C_macOS-0a6557)](#lessayer)
[![Code sous licence MIT](https://img.shields.io/badge/code-MIT-0a6557)](#licence)

![L'application en temps réel. Une personne lit : « Probably real », puis « Sounds real ». GPT-4o parle : « Probably synthetic », puis « Sounds synthetic »](docs/demo.webp)

<sub>L'application elle-même, en temps réel. Elle entend une vidéo à travers un haut-parleur (simulé) et un micro : une personne d'abord, puis GPT-4o. Elle n'a appris ni l'une ni l'autre de ces voix. La page existe en français et en anglais.</sub>

| | |
|---:|:---|
| **94 %** | des voix d'IA récentes reconnues : 86 % clairement, les autres comme « probablement synthétiques ». ElevenLabs, GPT-4o, Gemini 2.5, Sora 2 et 15 autres moteurs, dans 64 extraits qu'elle n'a jamais appris |
| **1,5&nbsp;s** | de parole avant la première réponse, une fois sur deux |
| **4 %** | des personnes prises pour une machine : une seule sur 24 |
| **15 s** | d'une nouvelle voix d'IA suffisent pour la lui apprendre |
| **0&nbsp;octet** | de votre son ne quitte votre ordinateur |

## L'essayer

Il faut [Python](https://www.python.org/downloads/) 3.10 ou plus.

```bash
git clone https://github.com/amen-hadded/is-this-voice-real
cd is-this-voice-real
pip install -r requirements.txt
python start.py --download
```

La page s'ouvre dans votre navigateur. Choisissez **Son de l'ordinateur** pour un appel ou une vidéo, **Microphone** pour une voix dans la pièce, **Enregistrement** pour un fichier.

`--download` va chercher une seule fois les deux meilleurs modèles, 263 Mo. Ensuite, Internet n'est plus nécessaire. Sur un ordinateur plus lent, `python start.py --download --model xl` ne prend que 81 Mo et répond deux fois plus vite.

On peut aussi vérifier un fichier dans le terminal, avec `python start.py entretien.mp3`. Et avec [uv](https://docs.astral.sh/uv/), une ligne suffit, sans rien cloner :

```bash
uvx --from git+https://github.com/amen-hadded/is-this-voice-real voicecheck --download
```

[Le guide](docs/GUIDE.md), en anglais, dit le reste : quel modèle choisir, comment vérifier une vidéo, comment lire les réponses.

## Suit-elle les voix d'aujourd'hui ?

![Les réponses sur les voix récentes, moteur par moteur](docs/front-voices.png)

ElevenLabs est le plus difficile. Les extraits sont peu nombreux et ont été réécoutés après chaque changement du modèle : lisez ces chiffres comme un ordre de grandeur.

Voici Max, le meilleur modèle du projet, à côté de détecteurs publiés, sur 208 extraits de huit collections publiques de deepfakes en arabe, chinois, anglais, japonais, russe, espagnol et d'autres langues. Rien n'en a été appris ici. Taux d'erreur égal, le plus bas est le meilleur :

| | Extraits propres | Avec bruit, écho, téléphone, haut-parleur... | Les mêmes, avec un seul seuil pour tout |
|---|:---:|:---:|:---:|
| **Max, le meilleur modèle de ce projet** | 2,1 % | **6,4 %** | **8,0 %** |
| [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2), dix premières couches | **0,8 %** | **6,4 %** | 11,9 % |
| XL, le modèle plus léger de ce projet | 5,8 % | 12,0 % | 15,7 % |
| [Codecfake](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Codecfake-W2V2-AASIST-CoTrain), entraînement mixte | 5,0 % | 13,7 % | 22,9 % |
| [AASIST](https://github.com/clovaai/aasist), une référence courante | 36,9 % | 41,0 % | 42,7 % |

La dernière colonne est la plus proche de l'usage réel : une application ne sait pas d'où vient une voix. Sur les extraits propres, les cinq meilleurs détecteurs d'un [classement public](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena) font mieux que Max, avec 0 à 1 % d'erreurs. Seuls leurs scores publiés ont servi : ils n'ont donc pas été essayés dans le bruit.

## Entend-elle la machine, ou seulement le ton ?

Un détecteur peut avoir raison pour une mauvaise raison. Si les voix d'IA de son entraînement ont un ton plat, il a peut-être seulement appris que plat veut dire faux. Alors 220 personnes ont été modifiées d'une seule façon à la fois, et Max a dû répondre de nouveau :

![Part des personnes dites synthétiques : 1 à 4 % quand leur ton change, 80 à 99,5 % quand une machine refait leur voix](docs/front-machine.png)

Avec une autre hauteur ou une autre mélodie, même celle d'une voix d'IA, au plus 4 % de ces personnes sont accusées. Quand une machine refait la même voix, avec les mêmes mots et le même ton, 80 à 99,5 % le sont. Et sur 275 paires d'un vrai extrait et d'un deepfake de la même personne, le vrai a toujours le meilleur score.

Vous pouvez poser la même question sur votre propre voix, avec [ffmpeg](https://ffmpeg.org/) et `pip install scipy` :

```bash
python research/twins.py try ma-voix.wav
```

## Lui apprendre une voix

Aucun détecteur ne connaît toutes les voix d'IA, et une entreprise peut changer la sienne du jour au lendemain. Quand Voice check en manque une, choisissez **Écouter et apprendre** et laissez parler la machine une quinzaine de secondes.

![Une leçon en cours. La voix de la personne est mise de côté, l'agent de Grok est appris et dit synthétique](docs/lesson.png)

<sub>Une conversation entre une personne et l'agent de Grok. La personne est mise de côté, la machine est apprise, et la page montre ce que serait la réponse sans la leçon.</sub>

Il n'y a aucun entraînement à attendre : la leçon agit pendant que la voix parle, puis elle est gardée sous la forme d'une courte signature, jamais du son. Si vous parlez à la machine, votre propre voix est reconnue à part.

- Dans 59 conversations imaginées avec des machines jamais rencontrées, celles-ci sont reconnues 95 % du temps quand elles reprennent la parole, au lieu de 81 %.
- Pour les machines qu'elle manque le plus souvent, une seule phrase fait passer de 23 à 61 %.

## Comment ça marche

![Du son à la réponse : la parole est trouvée, les dernières secondes traversent les premières couches de deux réseaux de la parole, et de petites décisions entraînées ici donnent la réponse](docs/how.png)

1. Le navigateur passe le son brut à un petit programme sur votre ordinateur. [Silero VAD](https://github.com/snakers4/silero-vad) y trouve la parole.
2. Quand une voix commence, tout ce qu'elle a dit est jugé chaque demi-seconde. Après quatre secondes, les quatre dernières sont jugées chaque seconde, et la réponse vient de la moyenne des six dernières.
3. Deux réseaux de la parole déjà publiés écoutent : les premières couches de [XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) et de [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2). Les traces d'une machine sont dans les premières couches, donc les autres sont laissées de côté. C'est ce qui permet de tourner sur un ordinateur portable.
4. Ce qui a été entraîné ici décide, à partir de sons passés par du bruit, des pièces, des téléphones, des vidéos et des haut-parleurs. Quand les signes sont faibles, la page dit « probablement » ou « incertain ».

Une réponse prend un tiers de seconde sur le processeur d'un ordinateur portable. Aucune carte graphique n'est nécessaire.

## Ce qu'elle ne sait pas faire

**Une réponse est un indice, pas une preuve. Ne vous en servez pas contre quelqu'un.**

- Elle accuse aussi des personnes, environ une sur 24 dans nos tests. Les mêmes personnes retrouvent souvent les mêmes erreurs : essayez d'abord votre propre voix.
- Une ligne téléphonique cache une partie des traces. Dans un test, 63 % des voix d'IA y étaient reconnues.
- Elle entend toutes les machines, aussi celles qui ne font que retoucher. Après un changement de hauteur dans un éditeur, ou avec certains correcteurs de justesse, 9 à 29 % de vraies personnes étaient dites synthétiques.
- Certaines voix sont plus difficiles : 79 % des extraits d'ElevenLabs sont reconnus, et 62 % d'un appel avec l'agent de Grok.
- Les tests sont petits. Le chant, les enfants et les accents marqués n'ont pas été testés, et la plupart des conditions étaient simulées.
- Sans `--download`, l'application utilise Compact, un modèle de 5,7 Mo qui sert seulement à l'essayer : il reconnaît 23 % des voix récentes.

## Pour la recherche

Tout a été entraîné sur un seul ordinateur portable, avec 562 Mo de téléchargements pour l'ensemble du projet. Chaque chiffre de cette page vient d'un script de ce dépôt, et les règles de chaque examen ont été écrites avant de le passer. Tout est raconté, en anglais, dans [le rapport](docs/REPORT.md) et dans [le protocole](research/PROTOCOL.md). On y lit par exemple :

- **Des détecteurs publics avaient appris le son propre.** L'un d'eux, fondé sur wav2vec 2.0, passe de 11 % d'erreurs sur des extraits propres à 43 % avec un léger bruit, et 56 % avec de l'écho, là où une pièce de monnaie donne 50.
- **Un haut-parleur cache les voix récentes à un détecteur qui n'en a jamais entendu.** Avant d'apprendre de telles voix, Max reconnaissait 77 % des extraits récents tels quels, et 27 % après une vidéo et un haut-parleur. C'est maintenant 92 et 80 %.
- **Les faux fabriqués à la maison ne préparent pas aux vrais synthétiseurs.** Entraîné seulement sur des enregistrements démontés puis reconstruits, un détecteur les reconnaît, et ne fait pas mieux que le hasard sur les voix de Microsoft.
- **Il manquait beaucoup de synthétiseurs, pas beaucoup de son.** 320 courts extraits de quelque 140 systèmes ont fait plus qu'un réseau de la parole plus grand.
- **Quatre de nos erreurs ont été trouvées en chemin.** Deux d'entre elles rendaient les résultats meilleurs qu'ils ne l'étaient. [La section 6](docs/REPORT.md#6-four-mistakes-caught-on-the-way) dit ce qu'elles cachaient.

## Aider

Le plus utile est une voix qui la trompe. [Dites-nous laquelle](https://github.com/amen-hadded/is-this-voice-real/issues/new/choose), en français ou en anglais : le moteur, la façon dont elle a été entendue, et ce que la page a répondu. [CONTRIBUTING.md](CONTRIBUTING.md) explique comment lancer les tests et changer le modèle.

Si le projet vous est utile, une étoile aide d'autres personnes à le trouver.

## Licence

Le code est sous [licence MIT](LICENSE). Les décisions des deux meilleurs modèles, XL et Max, sont réservées à un **usage non commercial** ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.fr)), parce que deux des collections de voix qui les ont formées le demandent. Le détail, fichier par fichier, est dans [licenses](licenses/README.md).

Pour citer ce travail, utilisez le bouton « Cite this repository » ou [CITATION.cff](CITATION.cff).

Il s'appuie sur le travail d'autres équipes : [AASIST](https://arxiv.org/abs/2110.01200), [Silero VAD](https://github.com/snakers4/silero-vad), [Whisper](https://arxiv.org/abs/2212.04356), [wav2vec 2.0](https://arxiv.org/abs/2006.11477), [XLS-R](https://arxiv.org/abs/2111.09296), [w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0) et [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2). Les crédits complets, avec les collections de voix, sont dans [le rapport](docs/REPORT.md).
