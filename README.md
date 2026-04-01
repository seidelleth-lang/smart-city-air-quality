# Modèle de Prédiction de la Qualité de l’Air

## Présentation du projet
Ce projet s’inscrit dans le cadre des Smart Cities et vise à développer un modèle de Machine Learning capable de prédire le niveau de monoxyde de carbone (CO) une heure à l’avance (H+1).

L’objectif est d’anticiper les pics de pollution et d’aider à la prise de décision pour la gestion de la qualité de l’air en milieu urbain.

## Données

- **Source** : UCI Air Quality Dataset (Kaggle)  
- **Localisation** : Pérouse, Italie  
- **Période** : Mars 2004 – Avril 2005  
- **Fréquence** : Données horaires  
- **Taille** : 9 357 observations après nettoyage  

### Variables principales :
- **Polluants** : CO, Benzène (C6H6), NOx, NO2, O3  
- **Météo** : Température, Humidité relative, Humidité absolue  
- **Capteurs** : PT08.S1 à PT08.S5  

## Méthodologie

### Nettoyage des données
- Remplacement des valeurs manquantes (-200) par NaN  
- Interpolation linéaire  
- Suppression des colonnes vides  

### Feature Engineering
Création de 20 variables :
- Variables temporelles : heure, jour, mois, week-end  
- Variables retardées : CO (1h, 24h)  
- Moyennes glissantes : 3h, 24h  
- Variables capteurs et météo  

### Division des données
- 80% entraînement (mars 2004 – décembre 2004)  
- 20% test (janvier 2005 – avril 2005)  
- Split temporel (respect de la structure des séries temporelles)  

## Modèles testés

| Modèle               | MAE   | RMSE  | R²    |
|--------------------|------|------|------|
| Gradient Boosting  | 0.374 | 0.565 | 0.815 |
| Random Forest      | 0.387 | 0.580 | 0.805 |
| Extra Trees        | 0.404 | 0.582 | 0.803 |
| Régression Linéaire| 0.425 | 0.636 | 0.766 |
| Ridge              | 0.425 | 0.636 | 0.766 |
| Decision Tree      | 0.574 | 0.865 | 0.566 |
| KNN                | 0.599 | 0.874 | 0.558 |
 **Modèle retenu : Gradient Boosting**
 
## Résultats

- **R² = 0.815** → 81.5% de la variance expliquée  
- **MAE = 0.374 mg/m³**  
- **RMSE = 0.565 mg/m³**  

###  Variables les plus importantes :
1. CO actuel  
2. CO (retard 1h)  
3. Moyenne glissante (3h)  
4. Capteur PT08.S1  
5. Benzène (C6H6)  

## Analyse et insights

- Deux pics de pollution : **7h–9h et 18h–20h** (trafic routier)  
- Pollution plus élevée en hiver (saisonnalité)  
- Forte corrélation entre CO et benzène (≈ 0.90)  
- Modèle performant avec peu de biais  

## Limites

- Données limitées à une seule ville  
- Période d’observation courte  
- Absence de données de trafic  
- Difficulté à prédire les pics extrêmes  

## Perspectives d’amélioration

- Intégration de données de trafic en temps réel  
- Ajout de variables météorologiques (vent, pression)  
- Utilisation de modèles de séries temporelles (LSTM, Prophet)  
- Extension à plusieurs villes  

## Technologies utilisées
- Python / R  
- Machine Learning (Gradient Boosting, Random Forest)  
- Analyse de données et Feature Engineering  

## Auteur
**Séidelle KITCHO**  
Master en Économétrie et Statistique Appliquée  


## 🎯 Type de projet
Data Science | Machine Learning | Smart City | Prédiction de séries temporelles
