# Multilayer Perceptron

Implémentation from scratch d'un perceptron multicouche (MLP) pour prédire si une tumeur du sein est **maligne (M)** ou **bénigne (B)**, à partir du dataset *Breast Cancer Wisconsin*.

Seul `numpy` est utilisé pour l'algèbre linéaire : feedforward, backpropagation et descente de gradient sont codés à la main.

## Installation

Le projet utilise [uv](https://docs.astral.sh/uv/) :

```bash
uv sync
```

## Utilisation

### 1. Séparer le dataset

```bash
uv run split.py data.csv [--ratio 0.8] [--seed 42] [--out data/]
```

| Argument | Défaut | Description |
|---|---|---|
| `dataset` | — | Chemin du CSV à séparer (obligatoire) |
| `--ratio` | `0.8` | Part des données utilisée pour l'entraînement |
| `--seed` | `42` | Graine aléatoire, pour obtenir un split reproductible |
| `--out` | `data/` | Dossier de sortie de `train.csv` et `validation.csv` |

### 2. Entraîner le modèle

*À venir.*

### 3. Prédire

*À venir.*

## Dataset

Un fichier CSV de 32 colonnes : un identifiant, le diagnostic (`M` / `B`) à prédire, et 30 caractéristiques numériques du noyau cellulaire. Les fichiers `.csv` ne sont pas versionnés (voir `.gitignore`).
