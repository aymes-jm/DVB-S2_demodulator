# Démodulateur DVB-S2 complet

Ce répertoire contient un démodulateur DVB-S2 en Python avec :

- les **28 MODCOD de la table 12** : QPSK, 8PSK, 16APSK et 32APSK ;
- les FECFRAME **normales (64 800 bits)** et **cortes (16 200 bits)** lorsque
  la norme les définit ;
- les trames **avec ou sans pilotes**, y compris la trame DUMMY ;
- la détection SOF/PLS, le suivi de phase/CFO avec les pilotes et les SOF,
  et la sélection de trames de MODCOD différents (ACM/VCM au niveau PLS) ;
- le décodage LDPC/BCH avec les bindings Python **AFF3CT / StreamPU** ;
- la désrandomisation PRBS, le contrôle CRC-8 des BBHEADER et l'écriture des
  DATA FIELD finaux ;
- une **GUI tkinter** avec constellation synchronisée à gauche, tableau
  d'octets à droite et paramètres de démodulation/PLS.

La référence normative est **ETSI EN 302 307-1 V1.4.1**, notamment les tables
5a/5b, 8 à 12 et les figures 7 à 13. Le module `dvbs2_specs.py` centralise les
tables partagées par le CLI, la GUI et les tests.

## Installation

Les dépendances Python directes et les outils de compilation sont consignés
dans `requirements.txt`. `matplotlib` est nécessaire pour `--plot` et pour la
constellation de la GUI. Le décodage FEC utilise
[`pyAFF3CT`](https://github.com/rtajan/pyaff3ct) et `streampu`. Tkinter fait
partie de l'installation système de Python (par exemple le paquet `python3-tk`
sous Debian/Ubuntu) ; il ne s'installe pas avec pip.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

git clone --recursive https://github.com/rtajan/pyaff3ct.git /tmp/pyaff3ct
.venv/bin/python -m pip install -v /tmp/pyaff3ct --no-build-isolation
```

Le clone récursif est important : il contient AFF3CT et ses sous-modules.
La compilation demande également un compilateur C++17 et CMake ≥ 3.18 (présents
dans l'environnement de référence). AFF3CT n'est pas publié sur PyPI ; sa
revision de référence est `adf63455c73a6ea192032b42a3499ec967b609cf`. Les
versions testées des autres paquets sont notamment Python 3.14.4, NumPy 2.5.5,
SciPy 1.18.1, Matplotlib 3.11.2 et StreamPU 1.5.0rc3.

Pour utiliser uniquement la démodulation jusqu'au démappage, ajoutez
`--no-fec` ; AFF3CT n'est alors pas importé.

## Exécution en ligne de commande

Avec la capture fournie :

```bash
.venv/bin/python demodulate_dvbs2.py \
  capture_8PSK_3_4_pilot_20261211_181105.iq \
  --descriptor capture_8PSK_3_4_pilot_20261211_181105.iq.json \
  --outdir demod_output --plot
```

Si le fichier I/Q est omis, le script utilise l'unique fichier `*.iq` du
répertoire courant. Le descripteur par défaut est `<fichier>.iq.json`.

Le descripteur accepte notamment :

| Champ | Signification |
|---|---|
| `sample_format` ou `format` | `int16_le` ou `float32_le` |
| `channel_order` | `["I", "Q"]` |
| `scale` ou `full_scale` | facteur de normalisation (32767 pour le int16 fourni) |
| `sample_rate_hz` ou `fs_hz` | fréquence d'échantillonnage |
| `n_samples` ou `captured_samples` | nombre de samples complexes à lire |
| `bandwidth_hz` | largeur utilisée pour les estimations spectrales |
| `center_frequency_hz` | fréquence RF informative ; le CFO baseband est estimé |
| `symbol_rate_hz` | Rs en sym/s ; utilisé si `--symbol-rate-hz` est absent |
| `rolloff` | roll-off SRRC ; utilisé si `--rolloff` est absent |
| `esn0_db` | Es/N0 du signal synthétique en dB (15 dB par défaut) |
| `baseband_center_offset_hz` | centre baseband en Hz ; `null` demande l’estimation PSD avant le filtre adapté |
| `timing_offset_s` | calage initial forcé si numérique ; `null` demande une estimation |
| `synthetic_timing_offset_s` | calage effectivement tiré par le générateur, pour reproduction uniquement |
| `cfo_hz` | CFO effectivement tiré, information de reproduction ; il n'est pas forcé au démodulateur |
| `gold_code` | numéro Gold PL ; `--auto-gold` demande la déduction automatique |
| `iq_file` ou `signal_file` | nom du fichier I/Q, résolu depuis le dossier du JSON |

Les paramètres radio absents sont estimés. Ils peuvent être forcés avec
`--symbol-rate-hz`, `--rolloff`, `--center-offset-hz` et
`--timing-offset-s`, ce qui est utile pour une capture difficile ou un test
synthétique.

Options principales :

| Option | Effet |
|---|---|
| `--gold-code N` | force le numéro de la séquence Gold PL ; sans cette option, utilise `gold_code` du descripteur puis déduction automatique depuis les DUMMY |
| `--auto-gold` | ignore `gold_code` du descripteur et déduit le PL depuis les DUMMY |
| `--sample-rate-hz N` (alias `--fs-hz`) | force Fs en échantillons/s au lieu de la valeur du descripteur |
| `--sps N`, `--span N` | échantillonnage après rééchantillonnage et filtre SRRC ; `--span 0` ou omission = longueur adaptive |
| `--pfa X`, `--max-candidates N` | seuil de fausse alarme et nombre de pics SOF examinés |
| `--no-fec` | s'arrête au démappage |
| `--no-text-outputs` | ne régénère pas `data_bits.txt`, `data_bitstream.txt` ni `decoded_bitstream.txt` |
| `--max-symbols N` | limite le nombre de symboles traités après le filtre adapté (défaut : tout le fichier) |
| `--ldpc-iterations N` | itérations maximales LDPC (50 par défaut) |
| `--llr-scale X`, `--llr-clip X` | échelle/limitation des LLR max-log |
| `--bch-backend auto\|python\|aff3ct` | backend du décodeur BCH |
| `--plot` | écrit aussi `constellation.png` |

## Chaîne de traitement

1. lecture et normalisation des échantillons complexes ;
2. estimation PSD/cyclospectre du centre, du rythme symbole, du roll-off et
   du calage, puis filtre adapté SRRC ;
3. banque d'hypothèses CFO avec les symétries QPSK (4), 8PSK (8), 16APSK (12)
   et 32APSK (48), raffinement itératif de la symétrie 48, résolution des alias
   par la SOF/PLS et la cohérence des phases SOF entre trames ;
4. détection des SOF de 26 symboles π/2-BPSK et décodage souple du PLS (64,7) ;
5. construction de chaînes par clé `(MODCOD, normal/court, pilotes)` et
   sélection non chevauchante des trames, y compris en cas de changement de
   MODCOD ;
6. déduction du code Gold par rétropropagation LFSR sur les DUMMY si aucun
   `--gold-code` n'est forcé, avec validation sur les DUMMY suivants, puis
   désentrelacement PL réinitialisé après chaque PLHEADER ;
7. estimation du résidu de fréquence avec les blocs de 36 pilotes et suivi de
   phase entre SOF et pilotes ; sans pilotes, le résidu est estimé sur les
   SOF successives ;
8. extraction des symboles de données (PLHEADER et pilotes exclus), démappage
   QPSK/8PSK/16APSK/32APSK et calcul des LLR max-log ;
9. inversion des entrelaceurs, décodage LDPC DVB-S2 et BCH avec AFF3CT ;
10. désrandomisation PRBS de chaque BBFRAME, analyse du BBHEADER, contrôle
    CRC-8 et extraction des DATA FIELD.

Pour le FEC, les groupes de trames de même clé `(MODCOD, normal/court,
pilotes)` sont concaténés afin de réutiliser un seul codec LDPC/BCH par
configuration ; les rapports et BBFRAME valides sont ensuite replacés dans
l'ordre d'origine. Les mots de constellation et les générateurs BCH sont
calculés une seule fois par configuration.

L'entrelaceur spécial **8PSK débit 3/5** est implémenté (ordre de colonnes
`2,1,0`, figures 7 et 8). Les codes BCH normaux utilisent GF(2^16), les codes
courts GF(2^14), y compris avec un fort raccourcissement. Les débits 9/10 n'ont
pas de FECFRAME courte dans la norme et sont rejetés proprement.

### Backend BCH

Les deux backends utilisent le polynôme primitif des tables ETSI 6a/6b
(`g1(x)`), et non le polynôme primitif par défaut d'AFF3CT. Cette distinction
est indispensable : avec les tailles `N`, `K` et `t` identiques, le générateur
par défaut d'AFF3CT produit un autre code BCH et rejette les BBFRAME réels.
Le builder natif `aff3ct.dec.bch` reçoit explicitement ce générateur pour
`--bch-backend aff3ct`.

Le décodeur BCH `STD` d'AFF3CT peut allouer des tampons quadratiques sur les
grands corps GF. Avec `--bch-backend auto`, le script utilise donc un repli
Python Berlekamp–Massey/Chien construit avec les tables GF normatives pour ces
corps. `--bch-backend aff3ct` reste disponible avec une mémoire suffisante.

### Filtrage adapté et contrainte d'échantillonnage

La demi-longueur SRRC est adaptative par défaut : **16 symboles** pour un
roll-off ≥ 0,20, **32** pour 0,10–0,20, **64** pour 0,05–0,10 et **128**
en dessous. Cette adaptation évite la troncature des queues SRRC à roll-off
faible. `--span N` force une valeur ; `--span 0` ou l'omission conserve le mode
adaptatif. Le CLI utilise aussi l'estimation PSD du centre avant le filtre
lorsque le descripteur a `baseband_center_offset_hz: null`.

Pour les captures longues, le filtre SRRC utilise une convolution
overlap-add par blocs de 262 144 échantillons, avec repli sur `upfirdn` en cas
de manque de mémoire. Cette implémentation conserve la convolution pleine et
évite les tampons FFT de toute la capture. L'acquisition réutilise les
échantillons déjà interpolés lorsque le calage est identique entre plusieurs
hypothèses CFO et utilise une corrélation directe pour la SOF de 26 taps,
plus rapide que la FFT sur ces fenêtres.

L'estimation initiale de Rs utilise la raie cyclostationnaire de `|IQ|²`.
Les captures doivent respecter strictement `Fs/Rs > 2` ; le CLI et la GUI
rejetent les configurations à `Fs/Rs <= 2`, notamment le cas limite `Fs = 2·Rs`.

## GUI tkinter

```bash
.venv/bin/python dvbs2_gui.py
# Ou avec une capture initiale :
.venv/bin/python dvbs2_gui.py capture_8PSK_3_4_pilot_20261211_181105.iq \
  --descriptor capture_8PSK_3_4_pilot_20261211_181105.iq.json
```

La GUI lance le même CLI dans un processus worker ; elle ne duplique pas le
moteur de démodulation. Elle permet de choisir le I/Q, le JSON, le répertoire
de sortie, le code Gold et les paramètres FEC. Le champ **Fs** est placé à côté
de **Rs** ; il reprend `sample_rate_hz` du descripteur et peut être forcé. Si le
JSON contient `iq_file`
ou `signal_file`, le champ I/Q est renseigné automatiquement ; un chemin
relatif est résolu depuis le dossier du JSON. Le champ **Gold** est vide par
défaut : le backend déduit alors le code Gold par rétropropagation sur les DUMMY,
le valide sur les trames suivantes et le renseigne dans le champ. Si une valeur
numérique est présente, elle est forcée puis vérifiée sur les DUMMY ; le journal
indique si cette vérification est valide ou invalide. Le champ **Nb symboles à traiter**
prend par défaut le nombre de symboles du fichier I/Q sélectionné
(`ceil(n_samples × Rs / Fs)`) et refuse de dépasser ce maximum ; le bouton
**Recalculer** actualise cette estimation après un changement de Rs ou de
fichier. Pendant le calcul, une barre de progression determinate affiche
**`Étape x/8 — description`** à chaque étape majeure, avec le temps écoulé et
le journal ; **Annuler** termine le processus, y compris s’il ignore SIGTERM.
Après un décodage, les champs Rs, roll-off, centre, calage, Gold, LDPC et BCH
sont renseignés à partir des métadonnées ; ils sont effacés lors d’un changement
de capture pour éviter de réutiliser d’anciens paramètres. **Centre grossier**,
**CFO estimé** et **CFO résiduel** sont des champs distincts : les deux derniers
sont en lecture seule et reprennent `total_initial_cfo_hz` et `residual_cfo_hz`
dans `metadata.json`.

La vue principale est organisée en quatre onglets :

- **Vue démodulateur** : constellation synchronisée et octets finaux ;
- **Signal synthétique** : génération d’une capture I/Q + JSON avec les
  paramètres radio, les DUMMY et le contenu des trames ;
- **Paramètres** : réglages du traitement regroupés par les huit étapes de la
  chaîne (lecture I/Q, estimation spectrale, filtre SRRC, acquisition
  SOF/CFO, Gold/synchronisation, démappage/LLR, FEC et sorties). Les valeurs
  sont transmises au CLI et rechargées depuis `metadata.json` après un traitement ;
- **Informations / journal** : paramètres de démodulation et journal, qui
  disposent ainsi de toute la hauteur disponible.

La légende IQ map est externe au graphique, compacte et limitée à six entrées.

- **Gauche** : constellation synchronisée, avec les points normatifs et les
  étiquettes de bits ; plusieurs MODCOD sont distingués par couleur en ACM.
  Les SLOTs DUMMY sont conservés en nuances de gris, avec la référence QPSK
  indicatrice en gris foncé. Les trames utiles utilisent une palette colorée
  distincte à chaque trame, sans gris ;
- **Droite** : vidage hexadécimal/ASCII classique des octets finaux, avec
  offset et 16 octets par ligne (les 8 192 premiers octets sont affichés pour
  rester réactif). Le fond change à chaque limite de trame : couleurs
  distinctes pour les trames utiles, nuances de gris pour les DUMMY
  consécutifs, y compris au milieu d’une ligne si la limite n’est pas alignée
  sur 16 octets ;
- **Informations / journal** : CFO, rythme symbole, roll-off, calage, cohérence des pilotes, EVM,
  nombre de symboles traités, MODCOD/PLS avec signification normal/court et
  pilots, paramètres FEC, nombres de trames LDPC/BCH et CRC-8. La référence
  **PLS DUMMY** (`MODCOD 0D`, `TYPE 00`, motif `0000000`) est également rappelée.

### Signal synthétique

L’onglet **Signal synthétique** génère un signal I/Q `int16_le` et son
descripteur `<fichier>.iq.json`. Il permet de régler Fs, Rs, le roll-off, la
durée, le PL/Gold, le MODCOD, le format normal/court, les pilotes, la
probabilité DUMMY (0,1 par défaut) et la graine aléatoire. Le contenu des
trames utiles peut être aléatoire, un compteur sur un octet ou une chaîne
UTF-8 répétée. La case **Encoder BCH/LDPC avec AFF3CT** produit des BBFRAME
valides ; décochez-la pour tester uniquement le démappage.

Le champ **Es/N0 (dB)** est configurable et vaut **15 dB par défaut**. Un AWGN
complexe est ajouté avant le filtrage SRRC : avec une énergie symbole moyenne
unitaire, la variance totale du bruit est `N0 = 10^(-Es/N0/10)` et chaque
composante I/Q reçoit `N0/2`. La graine rend également ce bruit reproductible.
Pour un cas de structure sans bruit, utilisez une valeur très élevée, par
exemple **100 dB**. Le Es/N0 ne garantit pas le décodage de tous les MODCOD :
à 15 dB, un 16APSK 3/4 peut rester au-delà de la correction BCH ; le cas
correspondant a été validé à **20 dB avec 60/60 trames valides**.

Le calage est tiré uniformément dans `[0, 1/Rs[` et le CFO dans
`[-0,1·Rs, +0,1·Rs]`. La graine rend ces tirages reproductibles. Le calage
et le CFO ne sont pas copiés comme corrections dans le démodulateur : le JSON
conserve leurs valeurs effectives dans `synthetic_timing_offset_s` et `cfo_hz`
pour l'audit, tandis que l'acquisition les estime. Une valeur explicite
`timing_offset_s` ou `cfo_hz` dans `SyntheticConfig` permet de forcer un cas de
test ; le calage explicite est alors consigné comme contrainte.

Le choix du MODCOD se fait dans un menu déroulant. Chaque entrée donne la
signification complète du PLS : numéro MODCOD, modulation et débit, nombre de
bits par symbole, format FEC normal/court, présence des pilotes et mot PLS.
Les cases **FEC court** et **Pilotes** actualisent les entrées et excluent les
combinaisons invalides.

La génération se fait dans un thread pour garder la GUI réactive. À la fin,
le I/Q et le JSON sont chargés automatiquement dans le démodulateur, avec Fs,
Rs, roll-off, Gold et la limite de symboles renseignés. Pour un CFO non nul,
`baseband_center_offset_hz` est `null` afin que le démodulateur estime le centre
par PSD avant le filtre ; le cas explicitement à CFO zéro conserve une correction
nulle. Le descripteur contient aussi `gold_code`. Si le champ Gold de la GUI est
vidé, `--auto-gold` est transmis au CLI pour refaire la déduction depuis les
DUMMY.

Le générateur est également utilisable sans la GUI :

```bash
.venv/bin/python - <<'PY'
from synthetic_signal import SyntheticConfig, generate_synthetic_signal

config = SyntheticConfig(
    fs=8000, rs=1000, rolloff=0.35, duration=4,
    pl=0, modcod=24, short=True, pilots=False,
    dummy_probability=0.1, content_mode="counter", encode_fec=False,
)
print(generate_synthetic_signal(config, "/tmp/synthetic.iq"))
PY
```

### Captures d’écran sur cas réels

**8PSK 3/4 avec pilotes — 44/44 trames FEC valides, EVM 5,543 %**

![GUI DVB-S2 — cas réel 8PSK 3/4](docs/images/gui_8psk_3_4_real.png)

**16APSK 3/4 avec trames DUMMY — 41/41 trames FEC valides, EVM 5,776 %**

![GUI DVB-S2 — cas réel 16APSK 3/4 avec DUMMY](docs/images/gui_16apsk_3_4_mixed_real.png)

**Onglet Informations / journal — 16APSK 4/5, Gold 1973 déduit des DUMMY, 23/23 trames FEC valides**

![GUI DVB-S2 — paramètres et journal du cas réel 16APSK 4/5](docs/images/gui_information_16apsk_4_5_real.png)

Une capture ne contenant que des trames **DUMMY** est traitée comme un résultat
valide, et non comme une erreur FEC : les trames et leurs PLS sont conservés
dans `frames.json`, le FEC est ignoré et la GUI affiche les 36 SLOTs de chaque
trame en symboles gris. Pour la visualisation uniquement, ces SLOTs sont
démappés en QPSK et packés dans `dummy_bytes.bin` (810 octets par trame,
PLHEADER exclu) ; ce ne sont pas des données FEC décodées.

Dans un **flux mixte utile + DUMMY**, les fichiers `display_symbols.iq`,
`display_bytes.bin` et `display_frames.json` conservent les deux types triés
par SOF. La GUI utilise ces fichiers pour afficher les trames utiles en
couleurs et les DUMMY en gris, sans modifier les données FEC des trames utiles.

## Sorties

Dans le répertoire `--outdir` :

| Fichier | Contenu |
|---|---|
| `data_symbols.iq` | symboles de données corrigés, `complex64` little-endian, I puis Q |
| `data_bits.txt` | bits démappés, une ligne par symbole, MSB d'abord |
| `data_bitstream.txt` | flux de bits démappés concaténé |
| `frames.json` | positions SOF, géométrie, phases, offsets de symboles/octets et qualité par trame |
| `fec_frames.json` | statut LDPC/BCH et corrections par trame |
| `bbframes.bin` | BBFRAME valides encore randomisés, bits packés MSB d'abord |
| `bbframes_clear.bin` | mêmes BBFRAME après désrandomisation PRBS |
| `bbheaders.json` | MATYPE, UPL, DFL, SYNC, SYNCD et CRC-8 de chaque BBHEADER |
| `payload.bin` | DATA FIELD finaux concaténés, sans bits de remplissage entre trames |
| `dummy_bytes.bin` | SLOTs DUMMY démappés QPSK indicatif et packés, avec offsets par trame dans `frames.json` |
| `display_symbols.iq` | symboles des trames utiles et des SLOTs DUMMY pour un flux mixte |
| `display_bytes.bin` | payload utile et octets DUMMY indicatifs intercalés par SOF |
| `display_frames.json` | type, offsets de symboles/octets et position SOF de chaque trame affichée |
| `transport_stream.ts` | paquets TS extraits uniquement si la synchronisation `0x47` est cohérente |
| `decoded_bitstream.txt` | BBFRAME randomisés en texte |
| `metadata.json` | paramètres radio, CFO, PLS, EVM, FEC, PRBS et CRC |
| `constellation.png` | graphique CLI si `--plot` est utilisé |

Seules les trames pour lesquelles LDPC et BCH sont valides sont écrites dans
les fichiers BBFRAME/payload. Les trames incomplètes en fin de capture sont
ignorées et restent documentées dans les métadonnées. Les trois dumps texte
`data_bits.txt`, `data_bitstream.txt` et `decoded_bitstream.txt` sont écrits
par défaut ; `--no-text-outputs` (ou la case correspondante de l'onglet
**Paramètres** de la GUI) les désactive sans supprimer les sorties binaires et
JSON nécessaires à la visualisation.

## Tests

Tests rapides (tables, mappings, PLS, PRBS/CRC, chaînes synthétiques et ACM) :

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Test FEC exhaustif optionnel, qui vérifie les 28 MODCOD normaux et les 24
MODCOD courts disponibles avec AFF3CT :

```bash
DVBS2_RUN_SLOW_TESTS=1 .venv/bin/python -m unittest discover \
  -s tests -p 'test_dvbs2_fec.py' -v
```

### Validation effectuée

- Capture fournie : **45 SOF**, **44 trames complètes**, **44/44 trames valides
  LDPC et BCH**, **44/44 BBHEADER CRC-8 valides**, EVM ≈ **5,543 %** ;
  `bbframes.bin` = **266 244 octets**, `payload.bin` = **130 938 octets**.
- Capture réelle composée uniquement de trames DUMMY : **299 trames DUMMY
  complètes détectées**, aucun décodage LDPC/BCH tenté, **968 760 symboles de
  SLOTs** et **242 190 octets indicatifs** conservés. Le test Tkinter vérifie
  les nuances de gris et les changements de fond aux limites de trames.
- Test GUI de 10 trames utiles 8PSK : symboles en palette colorée distincte
  par trame et fonds colorés alternés ; les gris restent réservés aux DUMMY.
- Flux mixte QPSK 9/10 : **11 trames utiles FEC valides** et **189 DUMMY
  complets** affichés ensemble (le 190e DUMMY est tronqué en fin de capture),
  avec couleurs utiles et gris DUMMY dans les deux vues.
- Capture 8PSK 2/3, FECFRAME courte, sans pilotes :
  **178/178 trames LDPC et BCH valides**, **178/178 CRC-8 BBHEADER valides**,
  EVM ≈ **6,721 %**, `payload.bin` = **135 102 octets**. Le backend BCH natif
  AFF3CT a également été validé sur une trame de cette capture. La porteuse
  canalisée correspondante donne aussi **178/178 trames et CRC-8 valides**
  (EVM ≈ **6,718 %**).
- Tests synthétiques FEC : **52 combinaisons MODCOD/longueur** (28 normales et
  24 courtes) validées avec le backend BCH Python ; le backend AFF3CT a aussi
  été contrôlé sur la chaîne 8PSK de référence. Le générateur GUI a été validé
  sur un aller-retour I/Q → démodulation, avec pilotes, DUMMY et **5/5 trames
  LDPC/BCH et CRC-8 valides**. Les tirages de calage et de CFO sont testés aux
  bornes ±10 % de Rs, avec estimation aveugle du calage et du CFO. Le modèle
  AWGN à 15 dB a aussi été validé sur QPSK 1/4 court : **2/2 trames LDPC/BCH
  et CRC-8 valides**.
- Tests de symboles : les **104 configurations non-DUMMY** (MODCOD,
  normal/court, avec/sans pilotes) passent SOF/PLS/Gold/démappage ; les tests
  CFO à 37 Hz passent également pour ces configurations.
- Captures I/Q synthétiques avec acquisition automatique : QPSK, 8PSK 3/5
  court avec pilotes, 16APSK et 32APSK ; les configurations FEC testées donnent
  **2/2 trames LDPC/BCH et 2/2 CRC-8**.
- Flux mixte QPSK/8PSK/32APSK : **6/6 trames FEC et 6/6 CRC-8**, avec les
  BBFRAME clairs attendus.
- Smoke test GUI tkinter réel : décodage QPSK complet, constellation, tableau
  de **3 982 octets** et métadonnées QPSK/CRC-8 affichés.

## Limites

- Le périmètre est **DVB-S2 table 12**, pas DVB-S2X/VLSNR ni les modes
  backward-compatible spécifiques.
- Le numéro Gold doit correspondre à l'émetteur (`--gold-code` si nécessaire).
  Une mauvaise valeur est détectée par une faible cohérence des pilotes.
- Sans pilotes, le suivi intra-trame repose sur les SOF ; une trame isolée
  offre moins d'information de phase que une trame avec pilotes. La qualité
  est indiquée par `mean_pilot_coherence: null` dans les métadonnées.
- L'extraction MPEG-TS est conservative : elle n'est faite que pour un flux
  packetisé dont les octets `0x47` sont cohérents. Sinon, utiliser
  `payload.bin` pour le flux générique/continu. La suppression de paquets
  nuls, l'ISSY et la fusion MIS ne sont pas réimplémentés.
- Les trames DUMMY sont détectées et affichées mais ignorées pour le FEC ; les
  trames tronquées ne sont pas décodées. Les octets `dummy_bytes.bin` sont une
  représentation QPSK indicative des SLOTs, pas une charge utile décodée.
- La GUI affiche les 8 192 premiers octets du tableau, mais `payload.bin` ou
  `dummy_bytes.bin` selon le cas contient le flux complet.
# DVB-S2_demodulator
