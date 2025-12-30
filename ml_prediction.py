import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
import sys
import builtins

# Configure logging: file + stdout
logging.basicConfig(
    filename='ml_prediction.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    encoding='utf-8'
)
logger = logging.getLogger()
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setLevel(logging.INFO)
logger.addHandler(stream_handler)

# Monkeypatch print to also log to file
_original_print = builtins.print
def _print_and_log(*args, **kwargs):
    _original_print(*args, **kwargs)
    try:
        logger.info(' '.join(str(a) for a in args))
    except Exception:
        _original_print('Failed to log print', file=sys.stderr)
builtins.print = _print_and_log

print("🤖 MACHINE LEARNING - Prédiction de Température")
print("=" * 70)

# Charger les données
df = pd.read_csv('donnees_iot.csv')
df = df[df['temperature'] != 'NaN']
df = df[df['temperature'] != 'ERROR']
df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
df['humidite'] = pd.to_numeric(df['humidite'], errors='coerce')
df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
df = df.dropna()

print(f"✅ {len(df)} données chargées\n")

# ========== FEATURE ENGINEERING ==========
print("🔧 Création des features...")

# 1. Features temporelles
df['temps_min'] = df['timestamp'] / 60
df['temps_heure'] = df['timestamp'] / 3600

# 2. Features lag (valeurs passées)
df['temp_lag_1'] = df['temperature'].shift(1)  # Température il y a 2 secondes
df['temp_lag_2'] = df['temperature'].shift(2)  # Il y a 4 secondes
df['temp_lag_3'] = df['temperature'].shift(3)  # Il y a 6 secondes
df['hum_lag_1'] = df['humidite'].shift(1)

# 3. Features rolling (moyennes mobiles)
df['temp_rolling_mean_5'] = df['temperature'].rolling(window=5, min_periods=1).mean()
df['temp_rolling_std_5'] = df['temperature'].rolling(window=5, min_periods=1).std()
df['hum_rolling_mean_5'] = df['humidite'].rolling(window=5, min_periods=1).mean()

# 4. Features dérivées
df['temp_change'] = df['temperature'].diff()  # Variation de température
df['hum_change'] = df['humidite'].diff()
df['temp_hum_ratio'] = df['temperature'] / (df['humidite'] + 1)
df['temp_hum_interaction'] = df['temperature'] * df['humidite']

# 5. Supprime les NaN créés par shift() et diff()
df = df.dropna()

print(f"✅ {df.shape[1]} features créées")
print(f"✅ {len(df)} lignes après nettoyage\n")

# ========== PRÉPARER LES DONNÉES ==========
print("📊 Préparation des données...")

# Features (X) et Target (y)
feature_columns = [
    'humidite', 'position_fenetre', 'temps_min',
    'temp_lag_1', 'temp_lag_2', 'temp_lag_3', 'hum_lag_1',
    'temp_rolling_mean_5', 'temp_rolling_std_5', 'hum_rolling_mean_5',
    'temp_change', 'hum_change', 'temp_hum_ratio', 'temp_hum_interaction'
]

X = df[feature_columns]
y = df['temperature']  # On prédit la température ACTUELLE

# Split train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False  # shuffle=False pour garder l'ordre temporel
)

print(f"📊 Train: {len(X_train)} samples")
print(f"📊 Test:  {len(X_test)} samples\n")

# ========== ENTRAÎNER LES MODÈLES ==========
print("🎓 Entraînement des modèles...\n")

# Modèle 1 : Random Forest
print("1️⃣ Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_mse = mean_squared_error(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

print(f"   MSE: {rf_mse:.3f}")
print(f"   MAE: {rf_mae:.3f}")
print(f"   R²:  {rf_r2:.3f}\n")

# Modèle 2 : Gradient Boosting
print("2️⃣ Gradient Boosting...")
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)

gb_mse = mean_squared_error(y_test, gb_pred)
gb_mae = mean_absolute_error(y_test, gb_pred)
gb_r2 = r2_score(y_test, gb_pred)

print(f"   MSE: {gb_mse:.3f}")
print(f"   MAE: {gb_mae:.3f}")
print(f"   R²:  {gb_r2:.3f}\n")

# Choisir le meilleur modèle
if rf_r2 > gb_r2:
    best_model = rf_model
    best_pred = rf_pred
    best_name = "Random Forest"
    best_r2 = rf_r2
    best_mae = rf_mae
else:
    best_model = gb_model
    best_pred = gb_pred
    best_name = "Gradient Boosting"
    best_r2 = gb_r2
    best_mae = gb_mae

print(f"🏆 Meilleur modèle : {best_name}")
print(f"   R² = {best_r2:.3f} (plus proche de 1 = meilleur)")
print(f"   MAE = {best_mae:.3f}°C (erreur moyenne)\n")

# ========== IMPORTANCE DES FEATURES ==========
print("📊 Importance des features :")
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head(10))
print()

# ========== SAUVEGARDER LE MODÈLE ==========
joblib.dump(best_model, 'modele_temperature.pkl')
print("✅ Modèle sauvegardé : 'modele_temperature.pkl'\n")

# ========== VISUALISATIONS ==========
print("🎨 Génération des visualisations...")

fig = plt.figure(figsize=(16, 10))

# 1. Prédictions vs Réalité
ax1 = plt.subplot(2, 2, 1)
ax1.scatter(y_test, best_pred, alpha=0.5, s=20)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax1.set_xlabel('Température Réelle (°C)', fontsize=12)
ax1.set_ylabel('Température Prédite (°C)', fontsize=12)
ax1.set_title(f'Prédictions vs Réalité (R²={best_r2:.3f})', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 2. Erreurs de prédiction
ax2 = plt.subplot(2, 2, 2)
errors = y_test - best_pred
ax2.hist(errors, bins=30, color='orange', alpha=0.7, edgecolor='black')
ax2.axvline(0, color='red', linestyle='--', linewidth=2)
ax2.set_xlabel('Erreur (°C)', fontsize=12)
ax2.set_ylabel('Fréquence', fontsize=12)
ax2.set_title(f'Distribution des Erreurs (MAE={best_mae:.2f}°C)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. Évolution temporelle des prédictions
ax3 = plt.subplot(2, 2, 3)
test_indices = range(len(y_test))
ax3.plot(test_indices, y_test.values, 'b-', label='Réel', linewidth=2, alpha=0.7)
ax3.plot(test_indices, best_pred, 'r--', label='Prédit', linewidth=2, alpha=0.7)
ax3.set_xlabel('Échantillon', fontsize=12)
ax3.set_ylabel('Température (°C)', fontsize=12)
ax3.set_title('Prédictions vs Réalité (série temporelle)', fontsize=14, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Importance des features (Top 10)
ax4 = plt.subplot(2, 2, 4)
top_features = feature_importance.head(10)
ax4.barh(top_features['feature'], top_features['importance'], color='steelblue')
ax4.set_xlabel('Importance', fontsize=12)
ax4.set_title('Top 10 Features les plus importantes', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('ml_prediction_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Graphique sauvegardé : 'ml_prediction_analysis.png'")
plt.show()

# ========== TEST DE PRÉDICTION ==========
print("\n" + "=" * 70)
print("🔮 TEST DE PRÉDICTION")
print("=" * 70)

# Prendre les 5 dernières valeurs pour prédire la suivante
derniere_ligne = df.iloc[-1][feature_columns].values.reshape(1, -1)
prediction_future = best_model.predict(derniere_ligne)[0]

print(f"\n📊 Conditions actuelles :")
print(f"   Température actuelle : {df.iloc[-1]['temperature']:.1f}°C")
print(f"   Humidité actuelle : {df.iloc[-1]['humidite']:.1f}%")
print(f"   Position fenêtre : {df.iloc[-1]['position_fenetre']}°")
print(f"\n🔮 PRÉDICTION :")
print(f"   Température prédite (prochaine mesure) : {prediction_future:.1f}°C")

# Recommandation intelligente
if prediction_future > 30:
    recommandation = "FERMER la fenêtre (température va monter)"
elif prediction_future < 15:
    recommandation = "OUVRIR complètement (température va baisser)"
else:
    recommandation = "VENTILATION normale"

print(f"   Recommandation : {recommandation}")

print("\n" + "=" * 70)
print("✅ ANALYSE MACHINE LEARNING TERMINÉE")
print("=" * 70)
