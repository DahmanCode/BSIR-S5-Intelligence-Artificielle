# TP1 – Régression linéaire : de la formule à Scikit-learn

## 1. Préparation de l'environnement

### 1.1 Les bibliothèques Python

Une bibliothèque (*Library*) est un ensemble de fonctions et d'outils déjà programmés que nous pouvons réutiliser dans nos projets.

Dans ce TP, nous utilisons principalement les bibliothèques suivantes :

### NumPy – Calcul numérique

NumPy (*Numerical Python*) est une bibliothèque destinée aux calculs numériques et mathématiques.

Principales fonctionnalités :
- Créer des tableaux numériques (`array`).
- Calculer des moyennes (`mean`).
- Effectuer des opérations mathématiques.
- Manipuler des données numériques.

Importation :

```python
import numpy as np
```

### Pandas – Manipulation des données

Pandas permet d'organiser, de manipuler et d'analyser des données sous forme de tableaux.

Principales fonctionnalités :
- Créer des tableaux (`DataFrame`).
- Lire des fichiers CSV et Excel.
- Analyser et filtrer des données.

Importation :

```python
import pandas as pd
```

### Matplotlib – Visualisation graphique

Matplotlib permet de représenter les données sous forme de graphiques.

Principales fonctionnalités :
- Nuages de points (`scatter`).
- Courbes (`plot`).
- Titres et noms des axes.
- Visualisation des résultats.

Importation :

```python
import matplotlib.pyplot as plt
```

### Scikit-learn – Machine Learning

Scikit-learn est une bibliothèque spécialisée dans l'apprentissage automatique (*Machine Learning*).

Dans ce TP, elle permet notamment de :
- Construire un modèle de régression linéaire (`LinearRegression`).
- Appliquer la régularisation Lasso (`Lasso`).
- Séparer les données d'entraînement et de test (`train_test_split`).
- Standardiser les variables (`StandardScaler`).
- Évaluer les performances du modèle (`mean_absolute_error`, `mean_squared_error`, `r2_score`).

Importation :

```python
from sklearn.linear_model import LinearRegression, Lasso
```

### 1.2 Résumé

| Bibliothèque | Utilisation principale |
|---|---|
| NumPy | Calcul numérique |
| Pandas | Manipulation des données |
| Matplotlib | Visualisation graphique |
| Scikit-learn | Apprentissage automatique |

Ces bibliothèques constituent les outils de base utilisés dans notre TP de régression linéaire.

## 1. Régression linéaire simple

### 1.1 Définition

La régression linéaire simple (*Simple Linear Regression*) est une méthode statistique et d'apprentissage automatique (*Machine Learning*) qui permet de modéliser la relation entre deux variables :

- **Variable indépendante (Independent Variable – X)** : la variable utilisée pour effectuer la prédiction.
- **Variable dépendante (Dependent Variable – Y)** : la variable que nous cherchons à prédire.

Exemple de notre TP :

- X : nombre d'heures d'étude.
- Y : note obtenue par l'étudiant.

L'objectif est de trouver une droite qui représente au mieux la relation entre ces deux variables.

### 1.2 Équation de la droite

L'équation de la régression linéaire est :

$$
\hat{y}=\beta_0+\beta_1x
$$

- $\hat{y}$ : valeur prédite (*Predicted Value*).
- $\beta_0$ : ordonnée à l'origine (*Intercept*).
- $\beta_1$ : pente (*Slope*).
- $x$ : valeur de la variable indépendante.

### 1.3 Comprendre la pente β₁

La pente représente la variation estimée de Y lorsque X augmente d'une unité.

Dans notre exemple :

$$
\beta_1 \approx 10.238
$$

Cela signifie qu'une heure d'étude supplémentaire correspond à une augmentation estimée d'environ 10,238 points de la note selon notre modèle.

- Pente positive : relation croissante.
- Pente négative : relation décroissante.
- Pente nulle : la droite est horizontale.

### 1.4 Méthode des moindres carrés ordinaires (OLS)

La méthode des moindres carrés (*Ordinary Least Squares – OLS*) permet de déterminer la droite qui minimise la somme des carrés des erreurs de prédiction.

La formule de la pente est :

$$
\beta_1 =
\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}
{\sum (x_i-\bar{x})^2}
$$

Dans notre TP :

- Moyenne des heures : $\bar{x}=4.5$.
- Moyenne des notes : $\bar{y}=47.5$.
- Numérateur : $430$.
- Dénominateur : $42$.

Donc :

$$
\beta_1=\frac{430}{42}\approx10.238
$$

### 1.5 Les opérations NumPy utilisées

**`np.array()`**

Crée un tableau NumPy (*NumPy array*), adapté aux calculs numériques.

Exemple :

```python
x = np.array([1, 2, 3, 4])
```

**`.mean()`**

Calcule la moyenne des valeurs d'un tableau.

```python
x_mean = x.mean()
```

**`np.sum()`**

Calcule la somme des éléments d'un tableau.

```python
total = np.sum(x)
```

**`** 2`**

Élève chaque élément au carré.

```python
carres = x ** 2
```

**La multiplication `*`**

Avec des tableaux NumPy de même taille, multiplie les éléments correspondants.

```python
produits = x_ecarts * y_ecarts
```

**La division `/`**

Permet de diviser deux valeurs.

```python
beta1 = numerateur / denominateur
```

### À retenir

NumPy permet d'effectuer des opérations sur des tableaux entiers sans devoir écrire une boucle pour traiter chaque élément individuellement. Cette propriété est appelée **vectorisation (Vectorization)**.


### 1.6 Comprendre l'ordonnée à l'origine β₀

L'ordonnée à l'origine (*Intercept*) représente la valeur prédite de Y lorsque X = 0.

Sa formule est :

$$
\beta_0=\bar{y}-\beta_1\bar{x}
$$

Dans notre exemple :

$$
\beta_0=47.5-(10.238095\times4.5)
$$

$$
\beta_0\approx1.429
$$

### 1.7 Équation finale du modèle

La régression linéaire simple utilise l'équation :

$$
\hat{y}=\beta_0+\beta_1x
$$

En remplaçant les coefficients calculés :

$$
\hat{y}=1.429+10.238x
$$

Cette équation permet de prédire une note à partir du nombre d'heures d'étude.

**Exemple :**

Pour un étudiant ayant étudié 5 heures :

$$
\hat{y}=1.429+(10.238\times5)
$$

$$
\hat{y}\approx52.619
$$

Le modèle prédit donc une note d'environ 52.62 points.

**Remarque :** β₀ est une valeur mathématique du modèle. Son interprétation pratique peut être limitée si zéro heure d'étude ne correspond pas à une situation représentée dans les données.

## Fonction de prédiction en Python

Une fonction (`function`) permet de regrouper des instructions pour les réutiliser.

Syntaxe :

`def nom_fonction(paramètres):`

- `def` : définit une fonction.
- Les paramètres : données reçues par la fonction.
- `return` : retourne le résultat.

Dans notre TP :

`predire(x, beta0, beta1)`

Cette fonction applique la formule :

$$
\hat{y} = \beta_0 + \beta_1 x
$$

## Évaluation d'un modèle de régression linéaire

Pour évaluer les prédictions, nous utilisons quatre métriques :

| **Métrique** | **Formule** | **Objectif** |
|---|---|---|
| MAE | $\frac{1}{n}\sum_{i=1}^{n}\lvert y_i-\hat{y}_i\rvert$ | Mesurer l'erreur absolue moyenne |
| MSE | $\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2$ | Pénaliser davantage les grandes erreurs |
| RMSE | $\sqrt{MSE}$ | Revenir à l'unité initiale |
| R² | $1-\frac{SS_{res}}{SS_{tot}}$ | Mesurer la proportion de variation expliquée |

**Avec :**

- $y_i$ : valeur réelle.
- $\hat{y}_i$ : valeur prédite.
- $\bar{y}$ : moyenne des valeurs réelles.
- $SS_{res}=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2$ : somme des carrés des résidus.
- $SS_{tot}=\sum_{i=1}^{n}(y_i-\bar{y})^2$ : somme totale des carrés.

**Résultats de notre exercice :**

- MAE = 2.381
- MSE = 5.952
- RMSE = 2.440
- R² = 0.9893

**À retenir :** MAE, MSE et RMSE mesurent les erreurs. R² mesure la capacité explicative du modèle.

### Question 1 – Interprétation des coefficients

Le modèle de régression linéaire est :

$
\hat{y} = \beta_0 + \beta_1 x
$

- **$\beta_1$ = 10.24 :** Chaque heure d'étude supplémentaire augmente la note prédite d'environ 10.24 points.
- **$\beta_0$ = 1.43 :** Si l'étudiant n'étudie aucune heure (x = 0), le modèle prédit une note d'environ 1.43 point.

**Sens pratique :** $\beta_0$ n'a pas forcément un sens pratique, car cette valeur est une prédiction mathématique et ne représente pas nécessairement la note réelle d'un étudiant qui n'étudie pas.

### Question 2 – Somme des résidus

La somme des résidus est égale à 0.

On ne peut pas utiliser cette somme seule comme mesure d'erreur, car les résidus positifs et négatifs peuvent s'annuler.

Par exemple : (+3) + (-3) = 0, alors que les deux prédictions comportent une erreur.

C'est pourquoi on utilise d'autres métriques :
- **$MAE$ :** moyenne des erreurs absolues.
- **$MSE$ :** moyenne des erreurs au carré.
- **$RMSE$ :** racine carrée de l'erreur quadratique moyenne.

## A.3 — Vérification avec Scikit-learn

### Objectif
Vérifier les coefficients de la régression linéaire calculés manuellement avec NumPy en utilisant Scikit-learn.

### Concepts appris
- `reshape(-1, 1)` : transforme les données en tableau 2D, format attendu par Scikit-learn.
- `LinearRegression()` : crée un modèle de régression linéaire.
- `fit(X, y)` : entraîne le modèle à partir des données.
- `intercept_` : représente le coefficient β₀ (ordonnée à l'origine).
- `coef_` : représente le coefficient β₁ (pente).

### Résultat attendu
- β₀ ≈ 1.4286
- β₁ ≈ 10.2381
- Les différences avec les coefficients calculés par NumPy sont proches de zéro.

### Conclusion
Scikit-learn confirme les résultats obtenus avec les formules mathématiques de NumPy. Les deux méthodes permettent de construire le même modèle de régression linéaire sur ces données.

## Partie B – Descente de gradient

### Objective
Understand how to find the coefficients of a linear regression model
progressively by minimizing the cost function.

### New concepts
- Gradient Descent: optimization algorithm.
- Cost Function: measures prediction error.
- Iteration: one optimization step.
- Minimization: reducing the model's error.

### Cost Function
$$
J(\beta_0,\beta_1)=
\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$


### Calcul des gradients

The gradients measure how the cost function changes when β₀ or β₁ changes.

- Gradient 
$
\frac{\partial J}{\partial \beta_0}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$
- Gradient 
$
\frac{\partial J}{\partial \beta_1}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$

### Update rules

$$
\beta_0 := \beta_0-\alpha\frac{\partial J}{\partial\beta_0}
$$

$$
\beta_1 := \beta_1-\alpha\frac{\partial J}{\partial\beta_1}
$$

### Important vocabulary
- Partial Derivative: dérivée partielle.
- Gradient: direction of change of the cost.
- Learning Rate (α): taux d'apprentissage.
- Iteration: one repetition of the algorithm.

### Gradient Descent — Implémentation Python

L'algorithme ajuste progressivement β₀ et β₁ pour minimiser la fonction de coût.

Les étapes :
1. Initialiser les coefficients.
2. Calculer les prédictions.
3. Calculer les erreurs.
4. Calculer les gradients.
5. Mettre à jour les coefficients.
6. Enregistrer le coût.

**Paramètres importants :**
- alpha : taux d'apprentissage.
- iterations : nombre d'itérations.
- cost_history : historique du coût.

### Comprendre l'implémentation de Gradient Descent

1. Initialisation : β₀ = 0 et β₁ = 0.
2. Prédiction : ŷ = β₀ + β₁x.
3. Erreurs : errors = ŷ - y.
4. Gradients : calcul des dérivées partielles.
5. Mise à jour : β = β - α × gradient.
6. Coût : calcul de la moyenne des erreurs au carré.
7. Résultats : coefficients optimisés et historique du coût.

**À retenir :**
- `alpha` contrôle la vitesse d'apprentissage.
- `iterations` détermine le nombre de répétitions.
- `cost_history` permet de suivre la convergence.