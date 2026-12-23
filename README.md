# Collinearity Detector

**Un petit laboratoire d'algèbre linéaire numérique : calculer le rang, retrouver une relation cachée entre variables, et comprendre ce que le bruit et les arrondis changent.**

*Comment savoir si plusieurs variables racontent en réalité la même chose ?* La question paraît simple. Pour y répondre sur ordinateur, il faut pourtant passer par le rang, le noyau, la SVD, et surtout répondre à une question plus délicate : **à partir de quand « presque nul » doit-il être considéré comme nul ?**

Ce projet implémente les méthodes principales (Gauss-Jordan avec pivot partiel, rang numérique par SVD, détection des dépendances), les confronte à des références (SymPy, NumPy), puis les met à l'épreuve sur des données dont on contrôle exactement le bruit.

<p align="center">
  <img src="docs/figures/detection_bruit.png" width="90%" alt="Rapport des valeurs singulières en fonction du bruit, avec la prédiction théorique et le seuil de détection">
  <br><em>Le rapport σ<sub>min</sub>/σ<sub>max</sub> croît exactement comme le prédit la théorie (en orange). La détection bascule là où cette droite croise le seuil.</em>
</p>

---

## En bref : ce que montre le projet

| Question | Réponse |
|---|---|
| Le détecteur retrouve-t-il une relation cachée ? | Oui. Avec $`x_3 = x_1 + 2x_2`$, il renvoie exactement $`(-1, -2, 1)`$, avec un résidu de $`2\times10^{-15}`$. |
| Peut-on **prédire** quand il cessera de la voir ? | Oui. La théorie annonce une bascule pour un bruit de $`5{,}958\times10^{-8}`$ ; on mesure $`5{,}963\times10^{-8}`$. |
| « Non détecté » veut-il dire « pas de colinéarité » ? | Non. Avec un bruit de $`10^{-2}`$, la relation est invisible pour le détecteur, alors qu'un statisticien parlerait de multicolinéarité **sévère**. |
| Un seuil absolu suffit-il pour le rang de Gauss ? | Non. Avec un seuil fixe de $`10^{-10}`$, la matrice $`10^{-12} I_3`$ avait un rang… 0. Le seuil est désormais relatif à l'échelle de la matrice. |

---

## Sommaire

1. [Les idées mathématiques](#1-les-idées-mathématiques)
2. [Les méthodes numériques](#2-les-méthodes-numériques)
3. [Résultats](#3-résultats)
4. [Validation](#4-validation)
5. [Limites et pistes](#5-limites-et-pistes)
6. [Installation et utilisation](#6-installation-et-utilisation)
7. [Conclusion](#7-conclusion)

---

## 1. Les idées mathématiques

### 1.1 Dépendance linéaire et noyau

On considère une matrice de données $`X \in \mathbb{R}^{m \times n}`$ : chaque ligne est une observation, chaque colonne une variable. Les colonnes sont **linéairement dépendantes** s'il existe un vecteur non nul $`v`$ tel que

```math
Xv = 0 .
```

Dans l'expérience, on construit volontairement $`x_3 = x_1 + 2x_2`$, c'est-à-dire $`-x_1 - 2x_2 + x_3 = 0`$. La relation est portée par le vecteur $`v = (-1, -2, 1)^T`$, qui appartient au **noyau** :

```math
\ker(X) = \lbrace  v \in \mathbb{R}^n \mid Xv = 0 \rbrace  .
```

Le **rang** compte les directions indépendantes des colonnes, et le théorème du rang relie les deux notions :

```math
\mathrm{rang}(X) + \dim \ker(X) = n .
```

Ici, $`n = 3`$ et la relation enlève une direction : le rang vaut 2 et le noyau est de dimension 1.

### 1.2 Mesurer une relation presque exacte

Quand la relation n'est pas exacte, on mesure à quel point elle s'en approche avec le résidu $`\Vert Xv\Vert _2`$, pour un vecteur **unitaire** ($`\Vert v\Vert _2 = 1`$). Sans cette normalisation, on rendrait le résidu aussi petit qu'on veut en multipliant simplement $`v`$ par un petit nombre.

### 1.3 La SVD répond directement à la question

La décomposition en valeurs singulières s'écrit $`X = U \Sigma V^T`$, avec $`\sigma_1 \ge \sigma_2 \ge \cdots \ge 0`$. Pour chaque vecteur singulier droit $`v_i`$ :

```math
\Vert X v_i\Vert _2 = \sigma_i .
```

La plus petite valeur singulière est donc **exactement le plus petit résidu possible** parmi toutes les combinaisons unitaires de colonnes, et $`v_{\min}`$ est la combinaison qui l'atteint. Chercher une quasi-dépendance revient à chercher une petite valeur singulière. Comme la notion de « petite » dépend de l'échelle des données, on la juge par rapport à la plus grande : c'est le rapport $`\sigma_{\min} / \sigma_{\max}`$.

---

## 2. Les méthodes numériques

Tout le code de calcul est dans `rank.py`.

### 2.1 Rang par Gauss-Jordan avec pivot partiel — `rank_gauss(A, tol=1e-10)`

L'algorithme met la matrice sous forme échelonnée réduite et compte les pivots. Par exemple :

```math
A = \begin{pmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 1 & 1 \end{pmatrix}
\medspace \longrightarrow\medspace 
\begin{pmatrix} 1 & 0 & -1 \\ 0 & 1 & 2 \\ 0 & 0 & 0 \end{pmatrix}
```

On trouve deux pivots, donc $`\mathrm{rang}(A) = 2`$. La forme réduite donne aussi la relation entre les colonnes : $`C_3 = -C_1 + 2C_2`$.

- **Pivot partiel.** À chaque étape, on choisit comme pivot le coefficient de plus grande valeur absolue dans la colonne, ce qui évite de diviser par de très petits nombres.
- **Seuil relatif.** Un pivot est considéré comme nul s'il vaut moins de $`\text{tol} \times \max_{ij}|A_{ij}|`$. La première version utilisait un seuil absolu ($`10^{-10}`$), et le rang dépendait alors de l'unité de mesure : $`10^{-12} I_3`$ avait un rang 0, et une matrice de rang 1 multipliée par $`10^{12}`$ avait un rang 2. Avec un seuil relatif, multiplier la matrice par une constante ne change plus le rang, et un test de propriétés le vérifie.

### 2.2 Rang numérique par SVD — `rank_svd(A, tol=None)`

On compte les valeurs singulières supérieures à

```math
\tau = \max(m, n)\medspace  \varepsilon_{\text{machine}}\medspace  \sigma_{\max} ,
```

la tolérance standard (celle de `numpy.linalg.matrix_rank`). Elle sert uniquement à absorber les **erreurs d'arrondi** du calcul flottant.

### 2.3 Détection des dépendances — `detect_dependencies(X, relative_tol=1e-8)`

La fonction retient les directions dont la valeur singulière est inférieure à

```math
\max\big(\tau,\medspace  \text{relative\_tol} \times \sigma_{\max}\big),
```

et renvoie trois éléments : toutes les valeurs singulières, les vecteurs de dépendance retenus et leurs rapports $`\sigma_i / \sigma_{\max}`$.

Les deux seuils répondent à deux questions différentes. $`\tau`$ demande : *cette valeur est-elle nulle aux arrondis près ?* `relative_tol` demande : *à partir de quel degré de précision une relation m'intéresse-t-elle ?* Toute la section 3.3 montre pourquoi cette distinction est importante.

---

## 3. Résultats

Le script `experiment.py` génère 1 000 observations avec $`x_1, x_2 \sim \mathcal{N}(0,1)`$ et

```math
x_3 = x_1 + 2x_2 + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \text{bruit}^2),
```

avec une graine fixe (`seed=42`).

### 3.1 Sans bruit : la relation cachée est retrouvée

| | Valeur |
|---|---|
| Valeurs singulières | $`78{,}20`$ ; $`31{,}52`$ ; $`6{,}4\times10^{-15}`$ |
| Rapport $`\sigma_{\min}/\sigma_{\max}`$ | $`8{,}2\times10^{-17}`$ (de l'ordre de la précision machine) |
| Rang numérique | 2 |
| Relation trouvée (normalisée pour que le coefficient de $`x_3`$ vaille 1) | $`(-1, -2, 1)`$ |
| Résidu maximal $`\max\lvert Xv \rvert`$ | $`1{,}9\times10^{-15}`$ |

### 3.2 Avec du bruit : une bascule prévisible

**Le raisonnement théorique.** Le long de la direction unitaire $`\hat v = (-1,-2,1)/\sqrt{6}`$, on a $`X\hat v = \varepsilon / \sqrt{6}`$. Le plus petit résidu possible vaut donc environ $`\Vert \varepsilon\Vert _2 / \sqrt 6`$. Comme $`\sigma_{\max}`$ ne bouge presque pas, le rapport est **proportionnel au bruit** :

```math
\frac{\sigma_{\min}}{\sigma_{\max}} \approx \frac{\Vert z\Vert _2}{\sqrt{6}\medspace \sigma_{\max}} \times \text{bruit} \approx 0{,}1678 \times \text{bruit},
```

où $`z`$ désigne le bruit tiré par le générateur, avant multiplication par l'écart-type. La détection s'arrête quand ce rapport dépasse $`10^{-8}`$, c'est-à-dire pour un bruit d'environ $`10^{-8} / 0{,}1678 \approx 5{,}96\times10^{-8}`$.

**La mesure.**

| Bruit | Rapport mesuré | Prédiction | Dépendance détectée |
|---:|---:|---:|:---:|
| $`0`$ | $`8{,}2\times10^{-17}`$ | — | oui |
| $`10^{-12}`$ | $`1{,}677\times10^{-13}`$ | $`1{,}678\times10^{-13}`$ | oui |
| $`10^{-8}`$ | $`1{,}677\times10^{-9}`$ | $`1{,}678\times10^{-9}`$ | oui |
| $`10^{-6}`$ | $`1{,}677\times10^{-7}`$ | $`1{,}678\times10^{-7}`$ | non |
| $`10^{-4}`$ | $`1{,}677\times10^{-5}`$ | $`1{,}678\times10^{-5}`$ | non |
| $`10^{-2}`$ | $`1{,}677\times10^{-3}`$ | $`1{,}678\times10^{-3}`$ | non |
| $`10^{-1}`$ | $`1{,}676\times10^{-2}`$ | $`1{,}678\times10^{-2}`$ | non |
| $`1`$ | $`1{,}477\times10^{-1}`$ | $`1{,}678\times10^{-1}`$ | non |

Une recherche par dichotomie situe la bascule à **$`5{,}963\times10^{-8}`$**, pour une prédiction de $`5{,}958\times10^{-8}`$ : un écart de 0,1 %. La prédiction ne s'écarte qu'au bruit $`1`$. Le bruit est alors assez fort pour modifier $`\sigma_{\max}`$ lui-même, et l'approximation du premier ordre ne tient plus.

### 3.3 « Non détecté » ne veut pas dire « sans danger »

Avec un bruit de $`10^{-2}`$, $`x_3`$ reste égal à $`x_1 + 2x_2`$ à 1 % près : pour une régression linéaire, c'est une **multicolinéarité sévère**. Pourtant, le détecteur répond « non ».

Pour comparer avec la pratique statistique, on utilise l'**indice de conditionnement** $`\kappa = \sigma_{\max}/\sigma_{\min}`$, calculé sur les colonnes ramenées à une norme 1. La règle empirique de Belsley, Kuh et Welsch considère qu'au-delà de **30** la colinéarité devient problématique.

| Bruit | Indice de conditionnement | Détecteur (`relative_tol=1e-8`) | Lecture statistique |
|---:|---:|:---:|---|
| $`10^{-6}`$ | $`4{,}4\times10^{6}`$ | non | colinéarité extrême |
| $`10^{-2}`$ | 444 | non | sévère |
| $`10^{-1}`$ | 44 | non | problématique |
| $`1`$ | 4,6 | non | faible |

Le seuil `relative_tol=1e-8` répond à une question **numérique** (« cette relation est-elle exacte à la précision près ? »), pas à une question **statistique** (« ces variables vont-elles rendre mon modèle instable ? »). Pour la seconde question, il faudrait un seuil bien plus large, de l'ordre de $`1/30`$, appliqué à des colonnes mises à l'échelle.

---

## 4. Validation

Les fonctions sont confrontées à des références indépendantes et à des propriétés mathématiques : **16 tests**, tous réussis.

| Fichier | Tests | Ce qui est vérifié |
|---|---:|---|
| `test_rank.py` | 2 | Gauss contre le rang exact de **SymPy** : 5 matrices choisies et 360 matrices entières aléatoires |
| `test_svd.py` | 2 | rang SVD contre `numpy.linalg.matrix_rank` : 1 matrice choisie et 1 000 matrices aléatoires |
| `test_numerical.py` | 4 | rang exact, perturbation détectée, perturbation trop petite ignorée, tolérance personnalisée |
| `test_detect.py` | 5 | dépendance exacte retrouvée, bruit faible détecté, bruit fort non détecté, entrées invalides refusées |
| `test_properties.py` | 3 | avec **Hypothesis** (100 cas chacun) : rang de $`A`$ = rang de $`A^T`$ ; dépendance construite toujours retrouvée ; rang inchangé si l'on multiplie $`A`$ par $`10^k`$, avec $`k`$ entre −12 et 12 |

Le typage est vérifié en mode strict : `mypy --strict` ne trouve aucune erreur dans les 7 fichiers.

**Un piège du calcul flottant trouvé en route.** Un test voulait vérifier qu'une perturbation de $`10^{-16}`$ sur le coefficient $`4`$ était ignorée. Mais en float64, $`4 + 10^{-16}`$ vaut **exactement** $`4`$ : l'écart entre deux flottants voisins de 4 est d'environ $`8{,}9\times10^{-16}`$. La matrice testée n'était donc pas perturbée du tout. Le test utilise désormais $`4\times10^{-15}`$, une perturbation qui existe bien en machine (le test le vérifie), et qui reste sous la tolérance.

**Ce que les tests ne prouvent pas.** Les 1 000 matrices gaussiennes aléatoires de `test_svd.py` sont presque sûrement de rang plein : ce test vérifie surtout l'accord avec NumPy dans le cas facile. Les cas de rang déficient sont couverts par les matrices choisies à la main et par les tests de propriétés.

---

## 5. Limites et pistes

**Limites actuelles**

- **Échelle des variables.** Les valeurs singulières dépendent de l'unité de chaque colonne : une variable exprimée en milliers pèse plus lourd qu'une variable exprimée en fractions. Il faut standardiser les colonnes avant une analyse statistique.
- **Matrices larges.** `detect_dependencies` exige $`m \ge n`$. Avec plus de variables que d'observations, la SVD réduite ne fournit pas toutes les directions du noyau.
- **Interprétation.** Un vecteur de dépendance décrit une combinaison de colonnes. Il ne désigne pas une variable à supprimer.
- **Données synthétiques.** Une seule relation, un bruit gaussien et trois variables : les données réelles sont plus complexes.

**Pistes**

1. Ajouter un mode « statistique » : colonnes standardisées, indices de conditionnement, et facteurs d'inflation de la variance (VIF) pour comparer.
2. Gérer le cas $`m < n`$ avec la SVD complète (`full_matrices=True`).
3. Appliquer le détecteur à un jeu de données réel, par exemple les variables explicatives d'une régression.

---

## 6. Installation et utilisation

Python ≥ 3.10.

```bash
git clone https://github.com/RDENOUX7/collinearity-detector.git
cd collinearity-detector

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python rank.py             # démonstration du rang de Gauss sur la matrice A
python experiment.py       # expérience complète + figure dans docs/figures/

python -m pytest -v        # 16 tests
python -m mypy --strict .  # typage strict
```

### Organisation

```text
collinearity-detector/
├── rank.py               # rank_gauss, rank_svd, detect_dependencies
├── experiment.py         # expérience sur le bruit, théorie et figure
├── test_rank.py          # Gauss contre SymPy
├── test_svd.py           # SVD contre NumPy
├── test_numerical.py     # cas numériques limites
├── test_detect.py        # détecteur de dépendances
├── test_properties.py    # propriétés (Hypothesis)
├── docs/figures/         # figure générée par experiment.py
├── requirements.txt
└── README.md
```

---

## 7. Conclusion

Le fil rouge du projet est une relation cachée, $`x_3 = x_1 + 2x_2`$, que la SVD retrouve exactement, puis qui disparaît peu à peu dans le bruit. Trois leçons s'en dégagent :

- **La théorie prédit le comportement numérique.** La valeur singulière minimale est le plus petit résidu possible. Le rapport croît linéairement avec le bruit, et la bascule de la détection se calcule à 0,1 % près avant même de lancer l'expérience.
- **Un seuil n'est jamais neutre.** Il doit suivre l'échelle des données, sinon le rang de Gauss dépend de l'unité de mesure. Et il doit correspondre à la question posée : un seuil numérique et un seuil statistique diffèrent de plusieurs ordres de grandeur.
- **Il faut tester ses tests.** Un test « réussi » vérifiait une perturbation qui n'existait pas en float64.

La prochaine étape naturelle est d'appliquer ces outils à des données réelles pour étudier la multicolinéarité en régression, cette fois avec un seuil adapté à la question statistique.
