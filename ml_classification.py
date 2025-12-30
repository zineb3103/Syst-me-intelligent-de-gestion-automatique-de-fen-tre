import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

print("MACHINE LEARNING - Classification d'Actions")
print("=" * 70)

# Charger les données
df = pd.read_csv('donnees_iot.csv')
df = df[df['temperature'] != 'NaN']
df = df[df['temperature'] != 'ERROR']
df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
df['humidite'] = pd.to_numeric(df['humidite'], errors='coerce')
df = df.dropna()

print(f"{len(df)} données chargées\n")

# ========== FEATURE ENGINEERING ==========
print("Création des features...")

df['temp_hum_interaction'] = df['temperature'] * df['humidite']
df['temp_hum_ratio'] = df['temperature'] / (df['humidite'] + 1)
df['temp_squared'] = df['temperature'] ** 2
df['hum_squared'] = df['humidite'] ** 2

# Features lag
df['temp_lag_1'] = df['temperature'].shift(1)
df['hum_lag_1'] = df['humidite'].shift(1)
df['action_lag_1'] = df['action'].shift(1)

# Rolling features
df['temp_rolling_mean_3'] = df['temperature'].rolling(window=3, min_periods=1).mean()
df['hum_rolling_mean_3'] = df['humidite'].rolling(window=3, min_periods=1).mean()

df = df.dropna()

print(f"{df.shape[1]} features créées")
print(f"{len(df)} lignes après nettoyage\n")

# ========== PRÉPARER LES DONNÉES ==========
feature_columns = [
    'temperature', 'humidite', 'position_fenetre',
    'temp_hum_interaction', 'temp_hum_ratio',
    'temp_squared', 'hum_squared',
    'temp_lag_1', 'hum_lag_1',
    'temp_rolling_mean_3', 'hum_rolling_mean_3'
]

# Encoder action_lag_1 si elle existe
if 'action_lag_1' in df.columns:
    from sklearn.preprocessing import LabelEncoder
    le_action_lag = LabelEncoder()
    df['action_lag_1_encoded'] = le_action_lag.fit_transform(df['action_lag_1'])
    feature_columns.append('action_lag_1_encoded')

X = df[feature_columns]
y = df['action']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

print(f"Train: {len(X_train)} samples")
print(f"Test:  {len(X_test)} samples")
print(f"Classes: {y.unique().tolist()}\n")

# ========== ENTRAÎNER LES MODÈLES ==========
print("Entraînement des modèles...\n")

# Modèle 1 : Random Forest
print("Random Forest...")
rf_clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
rf_clf.fit(X_train, y_train)
rf_pred = rf_clf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print(f"   Accuracy: {rf_acc:.3f} ({rf_acc*100:.1f}%)\n")

# Modèle 2 : Gradient Boosting
print("Gradient Boosting...")
gb_clf = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
gb_clf.fit(X_train, y_train)
gb_pred = gb_clf.predict(X_test)
gb_acc = accuracy_score(y_test, gb_pred)

print(f"   Accuracy: {gb_acc:.3f} ({gb_acc*100:.1f}%)\n")

# Choisir le meilleur
if rf_acc > gb_acc:
    best_clf = rf_clf
    best_pred = rf_pred
    best_name = "Random Forest"
    best_acc = rf_acc
else:
    best_clf = gb_clf
    best_pred = gb_pred
    best_name = "Gradient Boosting"
    best_acc = gb_acc

print(f"Meilleur modèle : {best_name}")
print(f"   Accuracy = {best_acc:.3f} ({best_acc*100:.1f}%)\n")

# ========== RAPPORT DE CLASSIFICATION ==========
print("Rapport de classification :")
print(classification_report(y_test, best_pred, zero_division=0))

# ========== MATRICE DE CONFUSION ==========
cm = confusion_matrix(y_test, best_pred)
print("\nMatrice de confusion :")
print(cm)
print()

# ========== IMPORTANCE DES FEATURES ==========
print("Importance des features :")
feature_importance_clf = pd.DataFrame({
    'feature': feature_columns,
    'importance': best_clf.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance_clf.head(10))
print()

# ========== SAUVEGARDER LE MODÈLE ==========
joblib.dump(best_clf, 'modele_action.pkl')
print("Modèle sauvegardé : 'modele_action.pkl'\n")

# ========== VISUALISATIONS ==========
print("Génération des visualisations...")

fig = plt.figure(figsize=(16, 10))

# 1. Matrice de confusion
ax1 = plt.subplot(2, 2, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=best_clf.classes_, 
            yticklabels=best_clf.classes_,
            ax=ax1)
ax1.set_xlabel('Prédiction', fontsize=12)
ax1.set_ylabel('Réalité', fontsize=12)
ax1.set_title(f'Matrice de Confusion (Accuracy={best_acc:.1%})', fontsize=14, fontweight='bold')

# 2. Distribution des prédictions
ax2 = plt.subplot(2, 2, 2)
pred_counts = pd.Series(best_pred).value_counts()
ax2.bar(pred_counts.index, pred_counts.values, color='steelblue', alpha=0.7)
ax2.set_xlabel('Action prédite', fontsize=12)
ax2.set_ylabel('Fréquence', fontsize=12)
ax2.set_title('Distribution des Prédictions', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

# 3. Importance des features
ax3 = plt.subplot(2, 2, 3)
top_features_clf = feature_importance_clf.head(10)
ax3.barh(top_features_clf['feature'], top_features_clf['importance'], color='coral')
ax3.set_xlabel('Importance', fontsize=12)
ax3.set_title('Top 10 Features (Classification)', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='x')

# 4. Comparaison Réel vs Prédit (série temporelle)
ax4 = plt.subplot(2, 2, 4)
test_indices = range(min(100, len(y_test)))  # Afficher seulement 100 premiers
ax4.plot(test_indices, y_test.values[:100], 'o-', label='Réel', alpha=0.7, markersize=4)
ax4.plot(test_indices, best_pred[:100], 'x-', label='Prédit', alpha=0.7, markersize=4)
ax4.set_xlabel('Échantillon', fontsize=12)
ax4.set_ylabel('Action', fontsize=12)
ax4.set_title('Prédictions vs Réalité (100 premiers)', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ml_classification_analysis.png', dpi=300, bbox_inches='tight')
print("Graphique sauvegardé : 'ml_classification_analysis.png'")
plt.show()

# ========== TEST DE PRÉDICTION INTERACTIF ==========
print("\n" + "=" * 70)
print("TEST DE PRÉDICTION INTERACTIF")
print("=" * 70)

scenarios = [
    {"temp": 32, "hum": 75, "description": "Chaud et humide"},
    {"temp": 18, "hum": 45, "description": "Froid et sec"},
    {"temp": 22, "hum": 60, "description": "Confortable"},
    {"temp": 35, "hum": 80, "description": "Très chaud et humide"},
]

for scenario in scenarios:
    temp = scenario["temp"]
    hum = scenario["hum"]
    desc = scenario["description"]
    
    # Créer les features pour ce scénario
    test_input = {
        'temperature': temp,
        'humidite': hum,
        'position_fenetre': 90,  # Valeur par défaut
        'temp_hum_interaction': temp * hum,
        'temp_hum_ratio': temp / (hum + 1),
        'temp_squared': temp ** 2,
        'hum_squared': hum ** 2,
        'temp_lag_1': temp,
        'hum_lag_1': hum,
        'temp_rolling_mean_3': temp,
        'hum_rolling_mean_3': hum,
    }
    
    if 'action_lag_1_encoded' in feature_columns:
        test_input['action_lag_1_encoded'] = 0  # Par défaut
    
    # Convertir en DataFrame
    test_df = pd.DataFrame([test_input])[feature_columns]
    
    # Prédire
    action_pred = best_clf.predict(test_df)[0]
    proba = best_clf.predict_proba(test_df)[0]
    
    print(f"\nScénario : {desc}")
    print(f"   Température : {temp}°C")
    print(f"   Humidité : {hum}%")
    print(f"   Action prédite : {action_pred.upper()}")
    print(f"   Probabilités :")
    for i, classe in enumerate(best_clf.classes_):
        print(f"      - {classe}: {proba[i]*100:.1f}%")

print("\n" + "=" * 70)
print("ANALYSE CLASSIFICATION TERMINÉE")
print("=" * 70)