# 🏠 Système IoT de Ventilation Intelligente avec Machine Learning

Projet Arduino + Python pour la collecte, l'analyse et la prédiction intelligente de données de température et d'humidité avec contrôle automatique d'une fenêtre motorisée.

## 📋 Description

Ce projet combine :
- **Arduino** : Collecte de données en temps réel via capteurs DHT11
- **Python** : Analyse des données et modèles de Machine Learning
- **Streamlit** : Dashboard interactif pour visualisation et prédictions

Le système utilise des modèles ML pour :
- **Prédire la température** future (Régression)
- **Recommander des actions** de ventilation (Classification)

## 🛠️ Composants Requis

### Matériel
- Arduino Uno (ou compatible)
- Capteur DHT11 (température et humidité)
- Servomoteur (contrôle de la fenêtre)
- Câbles de connexion

### Logiciel
- Arduino IDE
- Python 3.8+
- Bibliothèques Python (voir `requirements.txt`)

## 📦 Installation

### 1. Cloner le dépôt
```bash
git clone <url-du-repo>
cd Arduino
```

### 2. Créer un environnement virtuel Python
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Installer le code Arduino
1. Ouvrir `iot/iot.ino` dans Arduino IDE
2. Installer les bibliothèques nécessaires :
   - DHT sensor library
   - Servo
3. Téléverser le code sur l'Arduino
4. Noter le port COM utilisé (ex: COM5)

## 🚀 Utilisation

### 1. Collecte des données
Modifier le port COM dans `collecte_donnees.py` si nécessaire, puis :
```bash
python collecte_donnees.py
```
Les données sont sauvegardées dans `donnees_iot.csv`.

### 2. Analyse des données
```bash
python analyse_donnees.py
```
Génère des graphiques d'analyse dans `analyse_iot_complete.png`.

### 3. Entraînement des modèles ML

**Prédiction de température :**
```bash
python ml_prediction.py
```
Génère `modele_temperature.pkl` et `ml_prediction_analysis.png`.

**Classification d'actions :**
```bash
python ml_classification.py
```
Génère `modele_action.pkl` et `ml_classification_analysis.png`.

### 4. Dashboard interactif
```bash
streamlit run dashboard.py
```
Ouvre un dashboard web avec visualisations et prédictions en temps réel.

## 📁 Structure du Projet

```
Arduino/
├── iot/
│   └── iot.ino              # Code Arduino
├── collecte_donnees.py      # Script de collecte depuis Arduino
├── analyse_donnees.py       # Analyse exploratoire
├── ml_prediction.py         # Modèle ML de prédiction température
├── ml_classification.py     # Modèle ML de classification actions
├── run_ml_prediction.py     # Script d'exécution ML
├── dashboard.py             # Dashboard Streamlit
├── requirements.txt         # Dépendances Python
└── README.md               # Documentation
```

## 🤖 Modèles Machine Learning

### Modèle de Régression (Température)
- **Algorithme** : Random Forest / Gradient Boosting
- **Features** : 18 variables (lag, rolling, interactions)
- **Métriques** : R², MAE, MSE
- **Fichier** : `modele_temperature.pkl`

### Modèle de Classification (Actions)
- **Algorithme** : Random Forest / Gradient Boosting
- **Features** : 12 variables (température, humidité, interactions)
- **Classes** : ventilation, fermeture, ouverture, ouverture_max
- **Fichier** : `modele_action.pkl`

## 📊 Format des Données

Le fichier CSV généré contient :
- `timestamp` : Temps écoulé depuis le démarrage (secondes)
- `temperature` : Température en °C
- `humidite` : Humidité relative en %
- `position_fenetre` : Position du servomoteur (0-90°)
- `action` : Action effectuée (ventilation, fermeture, ouverture, etc.)

## 🔧 Configuration

### Modifier le port Arduino
Éditer `collecte_donnees.py` :
```python
PORT = 'COM5'  # Remplacer par votre port
```

### Ajuster les seuils de décision
Éditer `iot/iot.ino` :
```cpp
if (temperature > 30) {  // Seuil personnalisable
    // Action
}
```

## 📝 Notes

- Les fichiers générés (`*.csv`, `*.pkl`, `*.png`, `*.log`) ne sont pas versionnés
- Les bibliothèques Arduino sont dans `libraries/` (non versionnées)
- L'environnement virtuel `venv/` n'est pas versionné

## 📄 Licence

Ce projet est fourni tel quel, sans garantie.

## 👤 Auteur

Projet développé pour l'analyse IoT et le Machine Learning.

