import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Configuration graphique
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("📂 Chargement des données...")

try:
    df = pd.read_csv('donnees_iot.csv')
    print(f"✅ {len(df)} lignes chargées\n")
except FileNotFoundError:
    print("❌ Fichier 'donnees_iot.csv' introuvable")
    exit()

# Nettoyer les données
df = df[df['temperature'] != 'NaN']
df = df[df['temperature'] != 'ERROR']
df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
df['humidite'] = pd.to_numeric(df['humidite'], errors='coerce')
df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
df['position_fenetre'] = pd.to_numeric(df['position_fenetre'], errors='coerce')
df = df.dropna()  # Supprimer les lignes avec des valeurs manquantes

print(f"✅ {len(df)} lignes valides après nettoyage\n")

print("=" * 70)
print("📊 STATISTIQUES DESCRIPTIVES")
print("=" * 70)
print(df[['temperature', 'humidite', 'position_fenetre']].describe())
print()

# Calculs avancés
print("=" * 70)
print("📈 ANALYSES AVANCÉES")
print("=" * 70)

correlation = df['temperature'].corr(df['humidite'])
print(f"🔗 Corrélation Température-Humidité : {correlation:.3f}")

if correlation < -0.3:
    print("   → Corrélation négative : quand T↑, H↓")
elif correlation > 0.3:
    print("   → Corrélation positive : quand T↑, H↑")
else:
    print("   → Pas de corrélation significative")

print(f"\n📊 Distribution des actions :")
print(df['action'].value_counts())
print(f"\n📊 Pourcentages :")
print(df['action'].value_counts(normalize=True) * 100)

print(f"\n⏱️  Durée totale : {df['timestamp'].max():.0f} secondes ({df['timestamp'].max()/60:.1f} minutes)")
print(f"🌡️  Température : Min={df['temperature'].min():.1f}°C, Max={df['temperature'].max():.1f}°C, Moyenne={df['temperature'].mean():.1f}°C")
print(f"💧 Humidité : Min={df['humidite'].min():.1f}%, Max={df['humidite'].max():.1f}%, Moyenne={df['humidite'].mean():.1f}%")

# VISUALISATIONS
print("\n🎨 Génération des graphiques...")

fig = plt.figure(figsize=(18, 12))

# 1. Évolution temporelle (double axe)
ax1 = plt.subplot(2, 3, 1)
ax1.plot(df['timestamp']/60, df['temperature'], 'r-', linewidth=2, label='Température', alpha=0.8)
ax1.set_xlabel('Temps (minutes)', fontsize=12)
ax1.set_ylabel('Température (°C)', color='red', fontsize=12)
ax1.tick_params(axis='y', labelcolor='red')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')

ax2 = ax1.twinx()
ax2.plot(df['timestamp']/60, df['humidite'], 'b-', linewidth=2, label='Humidité', alpha=0.8)
ax2.set_ylabel('Humidité (%)', color='blue', fontsize=12)
ax2.tick_params(axis='y', labelcolor='blue')
ax2.legend(loc='upper right')

ax1.set_title('📈 Évolution Température & Humidité dans le temps', fontsize=14, fontweight='bold')

# 2. Scatter plot (Corrélation)
ax3 = plt.subplot(2, 3, 2)
scatter = ax3.scatter(df['temperature'], df['humidite'], 
                      c=df['position_fenetre'], cmap='RdYlGn', 
                      s=100, alpha=0.6, edgecolors='black')
ax3.set_xlabel('Température (°C)', fontsize=12)
ax3.set_ylabel('Humidité (%)', fontsize=12)
ax3.set_title(f'🔗 Corrélation (r={correlation:.2f})', fontsize=14, fontweight='bold')
plt.colorbar(scatter, ax=ax3, label='Position fenêtre (°)')
ax3.grid(True, alpha=0.3)

# Ligne de tendance
if len(df) > 1:
    z = np.polyfit(df['temperature'], df['humidite'], 1)
    p = np.poly1d(z)
    ax3.plot(df['temperature'], p(df['temperature']), "r--", alpha=0.8, linewidth=2, label='Tendance')
    ax3.legend()

# 3. Distribution des actions (Camembert)
ax4 = plt.subplot(2, 3, 3)
actions_count = df['action'].value_counts()
colors_pie = ['#ff9999','#66b3ff','#99ff99','#ffcc99']
wedges, texts, autotexts = ax4.pie(actions_count, labels=actions_count.index, 
                                     autopct='%1.1f%%', startangle=90,
                                     colors=colors_pie, textprops={'fontsize': 11})
ax4.set_title('⚙️ Distribution des Actions', fontsize=14, fontweight='bold')

# 4. Histogramme température
ax5 = plt.subplot(2, 3, 4)
ax5.hist(df['temperature'], bins=30, color='red', alpha=0.7, edgecolor='black')
ax5.axvline(df['temperature'].mean(), color='darkred', linestyle='--', 
            linewidth=2, label=f'Moyenne: {df["temperature"].mean():.1f}°C')
ax5.set_xlabel('Température (°C)', fontsize=12)
ax5.set_ylabel('Fréquence', fontsize=12)
ax5.set_title('🌡️ Distribution de la Température', fontsize=14, fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3)

# 5. Histogramme humidité
ax6 = plt.subplot(2, 3, 5)
ax6.hist(df['humidite'], bins=30, color='blue', alpha=0.7, edgecolor='black')
ax6.axvline(df['humidite'].mean(), color='darkblue', linestyle='--', 
            linewidth=2, label=f'Moyenne: {df["humidite"].mean():.1f}%')
ax6.set_xlabel('Humidité (%)', fontsize=12)
ax6.set_ylabel('Fréquence', fontsize=12)
ax6.set_title('💧 Distribution de l\'Humidité', fontsize=14, fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 6. Boxplot comparatif
ax7 = plt.subplot(2, 3, 6)
df_box = df[['temperature', 'humidite']].copy()
df_box.columns = ['Temp (°C)', 'Humidité (%)']
box_parts = df_box.boxplot(ax=ax7, patch_artist=True, return_type='dict')
for patch in box_parts['boxes']:
    patch.set_facecolor('lightblue')
ax7.set_title('📦 Boxplot - Dispersion des données', fontsize=14, fontweight='bold')
ax7.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analyse_iot_complete.png', dpi=300, bbox_inches='tight')
print("✅ Graphique sauvegardé : 'analyse_iot_complete.png'")
plt.show()

print("\n" + "="*70)
print("✅ ANALYSE TERMINÉE")
print("="*70)
print("\n📁 Fichiers générés :")
print("   - analyse_iot_complete.png (graphiques)")
print("   - donnees_iot.csv (données brutes)")