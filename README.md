# Détection des fraudes bancaires

## Projet Capstone - EMSI Marrakech

### Équipe
- Aymane Ikram
- Fatimaezzahra Chelligui
- Ali Taquahout

Encadrante : Mme Oumayma Ouedrhiri

## Objectif

Comparer TabM aux modèles classiques de machine learning
pour détecter les transactions bancaires frauduleuses.

## Jeux de données

- ULB Credit Card Fraud Detection
- IEEE-CIS Fraud Detection

## Modèles étudiés

- Régression logistique
- MLP
- CatBoost
- TabM et ses différentes variantes
- TabM PLE et Periodic
- Ensemble TabM + CatBoost

## Résultats principaux

Sur IEEE-CIS, en test final :

| Modèle | Average Precision |
|---|---:|
| TabM PLE Full | 49,15 % |
| CatBoost Full | 49,42 % |
| MLP | 40,95 % |
| Régression logistique | 35,56 % |
| Ensemble TabM + CatBoost | 51,12 % |

TabM avec PLE atteint le niveau de CatBoost sans
supériorité statistique démontrée.
L'ensemble reste une piste prometteuse à confirmer.

## Organisation du projet

- Archives : premières expérimentations
- Baselines : modèles de référence
- Preprocessing : préparation des données
- TabM_Experiments : variantes de TabM
- Contribution : perte adaptative et ablation
- Calibration : analyses de calibration
- IEEE_CIS_Nuit : expérimentations et analyses finales
- Results : résultats expérimentaux
- Documentation : documents du projet

## Installation

pip install -r requirements.txt

Les fichiers volumineux sont gérés par Git LFS.
L'utilisation des datasets reste soumise à leurs conditions d'accès.

