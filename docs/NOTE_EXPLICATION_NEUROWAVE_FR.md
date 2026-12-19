# Note d'explication détaillée — NeuroWave : code et interface utilisateur

## 1. Ce qu'est NeuroWave

NeuroWave est une **plateforme de laboratoire interactive** pour les communications sans fil,
construite autour d'un moteur de simulation Python existant et scientifique­ment validé.
Elle simule une liaison descendante NOMA (*Non-Orthogonal Multiple Access*) à domaine de
puissance pour **deux utilisateurs** : l'utilisateur 1 (faible) transmet en 64-QAM, l'utilisateur 2
(fort) en 256-QAM. Tous deux partagent la même fréquence ; le signal émis est leur superposition :

**x = √(α₁P)·s₁ + √(α₂P)·s₂,  α₁ + α₂ = 1**

où s₁ et s₂ sont des symboles QAM à énergie moyenne unité (E|s|² = 1). Chaque récepteur reçoit
**yₖ = hₖ·x + nₖ**, à travers son propre canal d'évanouissement hₖ (Rayleigh par défaut) et un bruit
gaussien complexe nₖ. Le projet compare le récepteur classique **SIC** (*Successive Interference
Cancellation*) à des **détecteurs neuronaux** entraînés, en mesurant le taux d'erreur binaire (BER)
en fonction du SNR. Le fait fondateur, vérifié expérimentalement : avec la bonne répartition de
puissance, SIC est déjà optimal et le meilleur réseau neuronal (AxisNet) atteint la borne optimale
théorique (MAP bit à bit) ; avec α₁ = 0,8 (exemple de l'énoncé d'origine), SIC présente un
**plancher d'erreur** qu'AxisNet supprime.

Le principe directeur de l'interface est strict : **chaque visualisation est alimentée par le
moteur réel** (`neurowave/`). Aucun graphique décoratif, aucune valeur fabriquée : le frontend
n'affiche que des données renvoyées par le backend FastAPI ou lues dans les études mesurées mises
en cache sous `results/`.

## 2. Architecture du code

### 2.1 Le moteur (`neurowave/` — inchangé dans ses mathématiques)

- **`system/modulation.py`** — QAM carrés (ordres 4, 16, 64, 256 uniquement), codage de Gray
  binaire réfléchi par axe, normalisation exacte E|s|² = 1. Les bits sont MSB-first [I|Q] ; I et Q
  portent des bits disjoints, ce qui rend la détection séparable par rail.
- **`system/channel.py`** — convention SNR unique dans tout le projet :
  SNR = 10·log₁₀(P/σ²), donc σ² = P·10^(−SNR/10) et n ~ CN(0, σ²) (σ²/2 par dimension).
  Il s'agit du **SNR symbole complexe** (= E_s/N₀), et non de E_b/N₀. Évanouissement Rayleigh
  (`h ~ CN(0, var_h)`), Rician (facteur K), mode AWGN pur (h constant), CSI parfaite ou estimée
  par moindres carrés sur pilotes.
- **`system/noma.py`** — `NomaConfig` (m1, m2, α₁, P, var_h1, var_h2) et `NomaDownlink.simulate()`
  qui génère bits, symboles, superposition, canaux, bruit et CSI estimée, en un tirage aléatoire
  ensemencé (reproductible).
- **`system/power_allocation.py`** — la géométrie de la superposition. Pour 64/256-QAM, SIC sans
  bruit n'est sans erreur que si **α₁ > 0,9823** (les « nuages » 256-QAM ne doivent pas franchir
  les seuils de décision 64-QAM). À **α₁\* = 0,9844**, la constellation superposée est une grille
  uniforme 16384-QAM (distance minimale maximale).
- **`detection/classical.py`** — trois détecteurs classiques : **SIC** (décoder s₁, reconstruire,
  soustraire, décoder s₂ — avec le facteur √α que le pseudo-code de l'énoncé omettait), **Joint ML**
  (plus proche des 16384 points superposés) et **Bitwise MAP** (posteriors bit à bit exacts :
  borne optimale de BER que tout réseau entraîné en BCE approxime). La méthode ajoutée `trace()`
  expose les intermédiaires de SIC (z, ŝ₁, résidu, ŝ₂) avec exactement la même arithmétique.
- **`detection/theory.py`** — BER semi-analytique exact (intégrales de CDF gaussiennes moyennées
  sur l'évanouissement), contre lequel les tests Monte-Carlo sont validés à 4σ près.
- **`dl/`** — données (SNR uniforme en dB, récepteur tiré au hasard, entrées `[Re z, Im z, SNR_eff]`
  avec z = y/ĥ), modèles : MLP de l'énoncé (2×64), MLP 3×256, **AxisNet** (sous-réseau partagé I/Q,
  caractéristiques de Fourier apprises, blocs résiduels conditionnés par le SNR via FiLM),
  **DeepSIC** (classifieur 64 voies → annulation → classifieur 256 voies), et l'ablation sans CSI
  (majorée au hasard 0,5 : sans phase connue, un symbole seul ne porte aucune information).
  Entraînement Adam + décroissance cosinus + arrêt précoce.
- **`evaluation/`** — moteur Monte-Carlo à nombres aléatoires communs (tous les détecteurs voient
  les mêmes symboles/canaux/bruit), intervalles de Wilson, complexité (paramètres, MACs, latence mesurée).

### 2.2 La plateforme (nouveau code autour du moteur)

- **`backend/`** (FastAPI) — couche de service fine : validation physique (rapports de la géométrie
  de puissance), exécutions interactives bornées et ensemencées renvoyant des traces échantillonnées
  **étiquetées par provenance** (observable par le récepteur / diagnostic du simulateur / dérivé),
  sweeps BER et entraînements en arrière-plan (SSE + annulation entre époques), registre de modèles
  inspectant les checkpoints **réellement chargés**, persistance SQLite (expériences : instantanés de
  configuration + graphe du Studio + seed + statut), rapports Markdown générés depuis les données
  mesurées, contenu pédagogique servi par topic.
- **`frontend/`** (React + TypeScript + Tailwind, React Flow, Plotly) — pur présentation :
  il ne recalcule jamais une détection ni un BER. L'état partagé (`SimulationConfig` unique) est
  édité à la fois par le canevas et le Designer ; les nœuds détecteurs activés déterminent les
  détecteurs de la prochaine exécution.

## 3. Ce qu'on observe dans l'interface — guide de visite

**Overview.** Cartes d'état (backend, version du moteur, nombre de checkpoints — 15 — et de scénarios),
tableau des BER mesurés à 60 dB de l'étude en cache (SIC ≈ MAP ≈ AxisNet ≈ 1,3·10⁻⁴ / 1,5·10⁻³ en
configuration `main`), résumé de la dernière exécution livesi elle existe, et les limites explicites
de la plateforme.

**Simulation Studio (l'écran central).** Le schéma-bloc du système est un graphe de nœuds manipulables :
sources → modulateurs → répartition de puissance → superposition → émetteur → canaux → récepteurs →
(détection directe | SIC en 4 sous-étapes : décoder ŝ₁, reconstruire, annuler, décoder ŝ₂) →
calculateur de BER → analyseur. On peut glisser, connecter, zoomer, cliquer un nœud pour éditer ses
paramètres (le panneau latéral écrit dans la même configuration que le backend valide), activer/désactiver
SIC ou le détecteur DL, choisir un checkpoint, réinitialiser le preset NOMA, exporter le schéma en PNG,
enregistrer l'expérience. La validation est double : structurelle (chaîne complète et connectée) et
physique (badge « SIC-séparable » ou « plancher d'erreur », marge de garde, α\* uniforme), recalculée
par le moteur à chaque modification.

**NOMA Designer.** Le formulaire complet des paramètres physiques : ordres par utilisateur, forces
moyennes de canal E|h₁|²/E|h₂|² (avec le rappel clé : la force *moyenne* n'ordonne pas les gains
*instantanés*), curseur α₁ avec α₂ dérivé, seuil de séparabilité et α\* affichés en direct, modèle
d'évanouissement, longueur de trame, mode CSI et pilotes, équations en contexte. Un encadré explicite
les limites : exactement deux utilisateurs, QAM carrés uniquement.

**Signal Visualization.** Après une exécution (SNR, symboles, seed dans la barre du Studio), huit vues
de constellation : s₁, s₂, x superposé, y₂ brut, z₂ égalisé, ŝ₁, résidu SIC, ŝ₂ — points idéaux en
grille + échantillons réels. Le lecteur d'échantillon (play/pause/pas/vitesse/curseur) synchronise
constellation et tableau d'inspection : bits, symboles, ĥ (observable, vert), h vrai et bruit vrai
(badges « diagnostic » — un vrai récepteur ne les voit jamais), verdicts de correction. En bas,
le tableau BER/SER mesuré par détecteur avec comptes d'erreurs et intervalles de Wilson
(les points à < 30 erreurs sont marqués « faible confiance »).

**Channel Laboratory.** Schéma conceptuel BS→U1/U2 (étiqueté « pas à l'échelle », aucun modèle
géométrique n'existe dans le moteur), histogrammes d'amplitude et de phase réels de l'exécution,
gain dans le temps, SNR effectif observable, SINR d'étape 1 dérivé étiqueté comme tel, et bouton
« comparaison AWGN pur » qui exécute réellement la même configuration sans évanouissement.

**SIC Visualization.** Les 7 étapes mathématiques sur les traces réelles de `trace()` :
réception → égalisation → décodage de ŝ₁ (les × rouges sont les vrais s₁, diagnostic) →
reconstruction → annulation → décodage de ŝ₂ → erreurs. Compteurs de annulation correcte/incorrecte
sur l'exécution, plus l'étude en cache de propagation d'erreur (part de BER₂ causée par un ŝ₁ faux,
comparaison avec l'annulation « génie »). On y comprend pourquoi seul le récepteur fort fait du SIC.

**Deep Learning Studio.** Registre des 15 checkpoints entraînés ; pour chacun : architecture lue dans
le modèle chargé (modules, formes tensorielles, nombre de paramètres — AxisNet : 58 551), statistiques
de poids mesurées, MACs, configuration d'entraînement, courbes d'historique (pertes/BER de validation,
ou les deux stages de DeepSIC), métriques sur le jeu tenu à part, et verdict de compatibilité avec la
configuration courante du Designer. Bouton « Évaluer sur la configuration courante » qui exécute le réseau.

**Training Center.** Formulaire (scénario, variante du zoo, époques, taux, batch, échantillons, seed,
mode « quick » fumée), démarrage d'un job en arrière-plan, courbes de perte en direct (SSE), journal,
annulation entre époques (les meilleurs poids sont sauvegardés). Pause/reprise affichées désactivées
avec la raison moteur — jamais simulées.

**Performance Analysis.** Les études mesurées en cache : BER vs SNR par scénario (échelle log,
théorie exacte en pointillés, comptes d'erreurs), balayage de puissance (SIC/ML exacts + MAP/AxisNet
Monte-Carlo, α optimaux), complexité, propagation d'erreur ; et l'onglet *Live* : BER/SER d'une
exécution unique ou d'un sweep lancé depuis l'interface. Exports PNG/SVG (barre Plotly) et CSV.

**Experiment Manager.** Instantanés immuables (configuration + graphe + seed + version), chargement
dans le Studio, exécution unique, duplication, archivage, suppression, comparaison de deux
expériences champ à champ. **Reports & Export** génère le rapport Markdown depuis l'instantané et ses
résultats mesurés (les sections sans mesure le disent explicitement). **Documentation & Learning**
sert 12 topics en trois niveaux (débutant/intermédiaire/avancé), écrits contre le code réel.

## 4. Parcours recommandé (5 minutes)

1. **Studio → preset `main` → Run** (30 dB, 20 000 symboles, SIC) → **Signal** : observer z₂ égalisé
   (grille nette), puis l'onglet résidu SIC. **SIC** : franchir les 7 étapes sur un échantillon.
2. **Designer → α₁ = 0,8** : le badge passe en rouge (« plancher d'erreur », seuil 0,9823) →
   **Run** : BER ≈ 0,28/0,33 malgré 40 dB. Réactiver le DL (AxisNet) sur le nœud DL : le BER chute
   vers ≈ 0,09/0,12 — l'effet démontré du réseau.
3. **Performance → BER vs SNR (main)** : SIC, MAP et AxisNet superposés ; basculer sur `spec` pour
   voir le plancher SIC et AxisNet rester sur la courbe MAP.
4. **DL Studio → AxisNet main** : vérifier les 58 551 paramètres et la courbe de validation ; comparer
   avec `mlp_spec` (U2 bloqué ≈ 0,46) et `mlp_nocsi` (≈ hasard), ce qui explique les choix d'architecture.

## 5. Limites assumées (affichées dans l'interface)

Deux utilisateurs et QAM carrés uniquement ; SIC dur (pas d'annulation douce) ; CSI parfaite ou LS ;
pas de modèle géométrique de propagation ; pause d'entraînement non supportée ; métriques GPU
absentes sur hôte CPU ; rapports Markdown uniquement (pas de PDF en v1) ; SER calculé pour les
exécutions lives mais non rétro-rempli pour les études en cache (BER seul y était stocké).

## 6. Lancer la plateforme

```powershell
# Terminal 1 (backend ; port 8000 par défaut — NEUROWAVE_API_PORT pour changer)
pip install -r backend/requirements.txt
python backend/run.py
# Terminal 2 (frontend)
cd frontend; npm install; npm run dev   # http://127.0.0.1:5173
```

Tests : `python -m pytest tests tests_api -q` (73 + 11) et `npm test` dans `frontend/` (7).
Documents d'audit, d'architecture et de bilan : `diagnostic/`. Captures : `docs/screenshots/`.
