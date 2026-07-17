# FIFA World Cup 2026 — Final Matches Outcome Prediction & Team Strength Modeling

Predicting the result of FIFA World Cup 2026 matches -- including the **Final** and the **Third-Place match** -- using only information known **before kickoff**, combining classical supervised classification with probabilistic team-strength (Bradley–Terry / Bayesian) models.

## Table of Contents

- [1. Dataset & Project Overview](#1-dataset--project-overview)
- [2. Part I — Match Outcome Classification Models](#2-part-i--match-outcome-classification-models)
- [3. Part II — Probabilistic Team Strength Modeling](#3-part-ii--probabilistic-team-strength-modeling)
- [4. Statistical Model Comparison — All Teams](#4-statistical-model-comparison--all-teams)
- [5. Methodology Summary](#5-methodology-summary)
- [6. Tech Stack](#6-tech-stack)
- [7. Limitations](#7-limitations)

---

## 1. Dataset & Project Overview

- **Source:** [FIFA World Cup 2026 Dataset — mominullptr](https://github.com/mominullptr/FIFA-World-Cup-2026-Dataset)
- **Core modeling table:** `match_prediction_features` — **104 matches × 66 columns**
  - **102 matches** with a known result → used for training/evaluation
  - **2 matches** with no result yet (held out as the true prediction targets):
    | match_id | Date | Home | Away | Stage |
    |---|---|---|---|---|
    | 103 | 2026-07-18 | France | England | Third-Place Match |
    | 104 | 2026-07-19 | Spain | Argentina | Final |
- **Supporting tables:** `matches`, `matches_detailed`, `match_events`, `match_team_stats`, `match_lineups`, `player_stats`, `squads_and_players`, `teams` (48), `referees`, `venues`, `tournament_stages`.
- **Feature categories used:**
  - Team-level: FIFA rank, Elo rating, squad average age/value/caps, previous-tournament average goals/xG/shots/possession/corners/fouls
  - Match-level: knockout flag, venue capacity/elevation, referee average cards, kickoff hour, tournament day
- **Target:** `match_result` — `H` (Home win) / `D` (Draw) / `A` (Away win), imbalanced toward Home win
- **Objective:** predict the outcome of the two remaining matches (Final, Third-Place) using models trained purely on pre-match data.

---

## 2. Part I — Match Outcome Classification Models

Supervised ML models (**Logistic Regression, Random Forest, XGBoost**) trained on engineered pre-match features to classify each match as **Home Win / Draw / Away Win**.

### 2.1 Data Preparation
- Leakage columns dropped: `home_score`, `away_score`, `result_type`, `home_xg`, `away_xg`
- Categorical columns label-encoded; numeric columns coerced/imputed
- 66 raw columns → **52 features** after cleaning (empty/constant/duplicate columns removed)
- Random-Forest–based feature importance ranking → **39 features** retained (importance threshold ≥ 0.01)
- Features standardized (`StandardScaler`)

Three training/evaluation strategies were run on the same feature set:

### 2.2 Strategy 1 — Train / Validation / Test Split (70/15/15, stratified)
Split sizes: **71 train / 15 validation / 16 test**.

| Model | Val Accuracy | Val F1 | Val ROC-AUC | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.467 | 0.363 | 0.628 | 0.500 | 0.474 | 0.821 |
| Random Forest | 0.600 | 0.521 | 0.673 | 0.625 | 0.509 | 0.791 |
| **XGBoost** | 0.533 | 0.446 | 0.600 | **0.750** | **0.719** | 0.815 |

**Best model (Test F1): XGBoost** — macro avg F1 = 0.72, weighted F1 = 0.75 on the 16-match test set.

**Predictions (XGBoost) for remaining matches:**

| Match | Home Win | Draw | Away Win | Predicted |
|---|---|---|---|---|
| France vs England | 45.8% | 2.6% | 51.6% | England |
| Spain vs Argentina | 43.6% | 7.1% | 49.2% | Argentina |

### 2.3 Strategy 2 — 3-Fold Cross-Validation + Fixed Test Set
Split: **86 (train+val) / 16 (test)**.

| Model | Mean CV Accuracy | Mean CV F1 | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.581 | 0.539 | **0.688** | **0.626** | 0.649 |
| Random Forest | 0.629 | 0.528 | 0.500 | 0.354 | 0.627 |
| XGBoost | 0.617 | 0.550 | 0.625 | 0.561 | 0.632 |

**Best model (Test F1): Logistic Regression** — accuracy 0.69, macro avg F1 = 0.63.

**Predictions (Logistic Regression) for remaining matches:**

| Match | Home Win | Draw | Away Win | Predicted |
|---|---|---|---|---|
| France vs England | 37.7% | 39.9% | 22.4% | Draw |
| Spain vs Argentina | 39.3% | 19.1% | 41.7% | Argentina |

### 2.4 Strategy 3 — Train + Test Only (no separate validation split)
All three models retrained and evaluated on the same held-out test set (16 matches):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.688** | 0.774 | 0.667 | 0.626 | 0.649 |
| Random Forest | 0.500 | 0.344 | 0.375 | 0.354 | 0.627 |
| XGBoost | 0.625 | 0.583 | 0.583 | 0.561 | 0.632 |

**Best model: Logistic Regression** (highest accuracy). Per-model predictions for the remaining matches:

| Match | Model | Home Win | Draw | Away Win | Predicted |
|---|---|---|---|---|---|
| France vs England | Logistic Regression | 37.7% | 39.9% | 22.4% | Draw |
| France vs England | Random Forest | 31.2% | 18.2% | 50.6% | England |
| France vs England | XGBoost | 23.9% | 2.4% | 73.6% | England |
| Spain vs Argentina | Logistic Regression | 39.3% | 19.1% | 41.7% | Argentina |
| Spain vs Argentina | Random Forest | 32.5% | 16.6% | 50.8% | Argentina |
| Spain vs Argentina | XGBoost | 52.3% | 9.6% | 38.1% | Spain |

**Takeaway:** across all three strategies, England is favored (or tied) over France for the Third-Place match, and Argentina is favored by 2 of 3 strategies to win the Final over Spain — though the small dataset (102 historical matches) makes these classification results noisy and strategy-dependent.

---

## 3. Part II — Probabilistic Team Strength Modeling

Unlike the classifiers above, these are **statistical/latent-variable models** that learn a continuous *team strength* parameter from historical match outcomes and convert strength differences into win/draw/loss probabilities. Each of the three approaches below is fit in **two variants** — draws excluded and draws included — so the effect of the draw-handling choice on the final ranking can be inspected directly.

### 3.1 Bradley–Terry Model

Two variants were fit via maximum-likelihood optimization (`scipy.optimize.minimize`, BFGS):

#### a) Standard Bradley–Terry (draws excluded)
Draws removed, binary win/loss model with a home-advantage term.
- Estimated home advantage: **0.712**
- Top 5 teams by normalized strength: Spain (1.000), Argentina (0.965), France (0.792), England (0.777), Belgium (0.686)

#### b) Davidson Bradley–Terry (draws included)
Extends the model with an explicit draw parameter so draws are modeled as their own outcome rather than discarded.
- Estimated home advantage: **0.491**; draw parameter: **0.077**
- Top 5 teams by normalized strength: Argentina (1.000), Spain (0.926), France (0.804), England (0.753), Colombia (0.645)

### 3.2 Bayesian Hierarchical Bradley–Terry Model

A hierarchical Bayesian version (PyMC, `ZeroSumNormal` team-strength prior, NUTS sampler — 4 chains × 3,000 draws, 1,500 tuning) that estimates a full posterior distribution over each team's strength rather than a single point estimate, giving credible intervals in addition to a ranking. Like the Bradley–Terry model above, this is fit in both a **draws-excluded** and a **Davidson draws-included** variant.

#### a) Draws excluded
- Estimated home advantage: **0.465**
- Top 5 teams (posterior mean strength, 90% credible interval):

| Team | Mean Strength | 90% CI |
|---|---|---|
| Spain | 2.431 | [0.323, 4.464] |
| Argentina | 2.327 | [0.227, 4.316] |
| France | 1.680 | [-0.034, 3.348] |
| England | 1.643 | [-0.082, 3.327] |
| Belgium | 1.136 | [-0.570, 2.884] |


#### b) Davidson (draws included)

| Team | Mean Strength | 90% CI |
|---|---|---|
| Argentina | 2.725 | [0.429, 4.948] |
| Spain | 2.468 | [0.332, 4.472] |
| France | 1.954 | [0.119, 3.766] |
| England | 1.699 | [-0.063, 3.430] |
| Colombia | 1.230 | [-0.427, 3.007] |

### 3.3 Hybrid Team Rating Model

Combines the **Bradley–Terry strength score** (historical win/loss signal) with a **Logistic Regression** fitted on team-level performance features (Elo difference, squad value difference, FIFA rank difference, possession/shots differentials), blended as:

`final_power = 0.6 × Bradley–Terry score + 0.4 × feature-based score`

#### a) Non-draw variant
(learned feature weights: Elo diff 1.214, value diff 0.908, rank diff 0.468, possession diff 0.207)

| Rank | Team | Final Power |
|---|---|---|
| 1 | Spain | 1.000 |
| 2 | Argentina | 0.922 |
| 3 | France | 0.826 |
| 4 | England | 0.785 |
| 5 | Belgium | 0.650 |

#### b) Davidson (draw-inclusive) variant
(learned feature weights: Elo diff 0.573, value diff 0.454, rank diff 0.203, possession diff 0.187)

| Rank | Team | Final Power |
|---|---|---|
| 1 | Spain | 1.000 |
| 2 | Argentina | 0.979 |
| 3 | France | 0.859 |
| 4 | England | 0.798 |
| 5 | Portugal | 0.695 |

---

## 4. Statistical Model Comparison — All Teams

All **five model variants** — Bradley–Terry (no-draw / Davidson), Bayesian Hierarchical (no-draw / Davidson), and Hybrid (no-draw / Davidson) — are compared here for **all 48 teams** in the tournament field, ranked by average normalized score across every variant (`IR Iran` only appears in the Davidson-based variants, since it doesn't feature in the draws-excluded training data).

| Rank | Team | BT (no draw) | BT (Davidson) | Bayesian (no draw) | Bayesian (Davidson) | Hybrid (no draw) | Hybrid (Davidson) | Avg. Score |
|---|---|---|---|---|---|---|---|---|
| 1 | **Spain** | 1.000 | 0.926 | 1.000 | 0.942 | 1.000 | 1.000 | **0.978** |
| 2 | **Argentina** | 0.965 | 1.000 | 0.973 | 1.000 | 0.922 | 0.979 | **0.973** |
| 3 | **France** | 0.792 | 0.804 | 0.807 | 0.825 | 0.826 | 0.859 | **0.819** |
| 4 | **England** | 0.777 | 0.753 | 0.797 | 0.767 | 0.785 | 0.798 | **0.780** |
| 5 | Colombia | 0.619 | 0.645 | 0.667 | 0.661 | 0.593 | 0.650 | **0.639** |
| 6 | Belgium | 0.686 | 0.591 | 0.667 | 0.592 | 0.650 | 0.628 | **0.636** |
| 7 | Morocco | 0.656 | 0.606 | 0.638 | 0.632 | 0.630 | 0.585 | **0.625** |
| 8 | Switzerland | 0.636 | 0.573 | 0.632 | 0.593 | 0.559 | 0.540 | **0.589** |
| 9 | Portugal | 0.555 | 0.563 | 0.510 | 0.522 | 0.648 | 0.695 | **0.582** |
| 10 | Norway | 0.592 | 0.609 | 0.608 | 0.616 | 0.494 | 0.526 | **0.574** |
| 11 | Netherlands | 0.554 | 0.518 | 0.600 | 0.553 | 0.572 | 0.575 | **0.562** |
| 12 | Brazil | 0.458 | 0.523 | 0.527 | 0.554 | 0.537 | 0.609 | **0.535** |
| 13 | Mexico | 0.500 | 0.543 | 0.587 | 0.614 | 0.465 | 0.497 | **0.534** |
| 14 | Egypt | 0.525 | 0.525 | 0.473 | 0.480 | 0.452 | 0.481 | **0.489** |
| 15 | Croatia | 0.440 | 0.460 | 0.414 | 0.422 | 0.506 | 0.556 | **0.466** |
| 16 | IR Iran | — | 0.471 | — | 0.412 | — | 0.499 | **0.461** |
| 17 | USA | 0.392 | 0.434 | 0.416 | 0.441 | 0.430 | 0.479 | **0.432** |
| 18 | Germany | 0.351 | 0.357 | 0.412 | 0.409 | 0.480 | 0.506 | **0.419** |
| 19 | Uruguay | 0.360 | 0.442 | 0.295 | 0.327 | 0.461 | 0.615 | **0.417** |
| 20 | Austria | 0.425 | 0.414 | 0.387 | 0.380 | 0.427 | 0.438 | **0.411** |
| 21 | Cabo Verde | 0.376 | 0.533 | 0.322 | 0.422 | 0.304 | 0.496 | **0.409** |
| 22 | Canada | 0.419 | 0.371 | 0.401 | 0.375 | 0.416 | 0.383 | **0.394** |
| 23 | Japan | 0.353 | 0.387 | 0.373 | 0.390 | 0.398 | 0.438 | **0.390** |
| 24 | Algeria | 0.439 | 0.362 | 0.374 | 0.344 | 0.427 | 0.378 | **0.387** |
| 25 | Saudi Arabia | 0.377 | 0.447 | 0.330 | 0.343 | 0.321 | 0.472 | **0.382** |
| 26 | Australia | 0.340 | 0.407 | 0.355 | 0.382 | 0.360 | 0.426 | **0.378** |
| 27 | Congo DR | 0.371 | 0.437 | 0.322 | 0.359 | 0.324 | 0.408 | **0.370** |
| 28 | Paraguay | 0.394 | 0.379 | 0.330 | 0.346 | 0.369 | 0.366 | **0.364** |
| 29 | Côte d'Ivoire | 0.336 | 0.344 | 0.361 | 0.368 | 0.352 | 0.370 | **0.355** |
| 30 | Sweden | 0.324 | 0.345 | 0.307 | 0.321 | 0.380 | 0.408 | **0.348** |
| 31 | Ghana | 0.281 | 0.400 | 0.257 | 0.341 | 0.301 | 0.404 | **0.331** |
| 32 | Senegal | 0.345 | 0.283 | 0.275 | 0.243 | 0.432 | 0.399 | **0.330** |
| 33 | Ecuador | 0.322 | 0.256 | 0.315 | 0.272 | 0.384 | 0.358 | **0.318** |
| 34 | Türkiye | 0.262 | 0.285 | 0.230 | 0.250 | 0.356 | 0.389 | **0.295** |
| 35 | Bosnia and Herzegovina | 0.281 | 0.331 | 0.271 | 0.306 | 0.258 | 0.303 | **0.292** |
| 36 | Scotland | 0.237 | 0.245 | 0.252 | 0.256 | 0.239 | 0.260 | **0.248** |
| 37 | South Korea | 0.184 | 0.173 | 0.234 | 0.230 | 0.270 | 0.241 | **0.222** |
| 38 | South Africa | 0.224 | 0.199 | 0.243 | 0.240 | 0.203 | 0.169 | **0.213** |
| 39 | New Zealand | 0.162 | 0.262 | 0.105 | 0.175 | 0.144 | 0.237 | **0.181** |
| 40 | Qatar | 0.126 | 0.209 | 0.104 | 0.163 | 0.182 | 0.235 | **0.170** |
| 41 | Uzbekistan | 0.150 | 0.108 | 0.067 | 0.061 | 0.220 | 0.198 | **0.134** |
| 42 | Iraq | 0.145 | 0.072 | 0.078 | 0.056 | 0.209 | 0.136 | **0.116** |
| 43 | Czechia | 0.060 | 0.067 | 0.084 | 0.104 | 0.184 | 0.162 | **0.110** |
| 44 | Panama | 0.074 | 0.065 | 0.024 | 0.030 | 0.208 | 0.201 | **0.100** |
| 45 | Curaçao | 0.048 | 0.128 | 0.077 | 0.128 | 0.057 | 0.119 | **0.093** |
| 46 | Jordan | 0.109 | 0.046 | 0.046 | 0.042 | 0.168 | 0.101 | **0.085** |
| 47 | Tunisia | 0.033 | 0.006 | 0.000 | 0.000 | 0.151 | 0.127 | **0.053** |
| 48 | Haiti | 0.000 | 0.000 | 0.034 | 0.036 | 0.000 | 0.000 | **0.012** |

**Key findings:**
- **Spain, Argentina, France, and England form a consistent top-4 across every model and variant** — no other team breaks into this group under any method.
- The only disagreement among methods is the **#1 vs #2 ordering of Spain and Argentina**: models that exclude draws (standard BT, Bayesian, non-draw Hybrid) rank **Spain** first; the draw-aware Davidson Bradley–Terry ranks **Argentina** first, and the Davidson-based Hybrid keeps Spain first but narrows the gap to Argentina considerably (0.979 vs 1.000).
- **France consistently outranks England** by a small margin in every probabilistic model, agreeing directionally with 2 of 3 classification strategies that favor England only slightly or not at all for the Third-Place match.
- Colombia, Belgium, and Morocco are the most consistent "best of the rest" just outside the top 4, but their relative order shifts depending on whether draws and feature-based signals are incorporated.
- Haiti, Tunisia, and Jordan sit at the bottom of every variant, forming the clearest consensus at the low end of the field.

---

## 5. Methodology Summary

| Stage | Approach |
|---|---|
| Data leakage control | Post-match columns (score, xG, result type) removed prior to any modeling |
| Feature engineering | Datetime decomposition, label encoding, feature-importance-based selection (39 final features) |
| Classification models | Logistic Regression, Random Forest, XGBoost — evaluated under 3 strategies (holdout, cross-validation, train+test) |
| Probabilistic models | Bradley–Terry (MLE), Davidson Bradley–Terry (draw-aware MLE), Bayesian Hierarchical Bradley–Terry (PyMC/NUTS), Hybrid (Bradley–Terry + Logistic Regression blend) — each fit in both a draws-excluded and a draws-included (Davidson) variant |
| Evaluation metrics | Accuracy, Precision, Recall, F1, ROC-AUC (macro, one-vs-rest), confusion matrices |

## 6. Tech Stack

`Python` · `pandas` / `numpy` · `scikit-learn` · `XGBoost` · `scipy.optimize` · `PyMC` / `ArviZ` · `matplotlib` / `seaborn` / `networkx`

## 7. Limitations

- Only **102 labeled historical matches** are available for training — a small sample for 3-class classification, which explains the variance in results across strategies.
- Classification metrics (especially for Random Forest) fluctuate noticeably between evaluation strategies, indicating sensitivity to the train/test split.
- The probabilistic team-strength models (Bradley–Terry, Bayesian, Hybrid) were used for **ranking** in this notebook; converting their outputs into match-level win/draw/loss probabilities for the Final and Third-Place match was not implemented.
