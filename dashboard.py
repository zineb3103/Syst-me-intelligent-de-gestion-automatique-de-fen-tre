import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import joblib
import numpy as np

st.set_page_config(
    page_title="IoT Dashboard",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Dashboard IoT - Système de Ventilation Intelligente")

# ========== FONCTION HELPER POUR PRÉPARER LES FEATURES ==========
def encode_action(action):
    """Encode une action en utilisant le même ordre que LabelEncoder (ordre alphabétique)"""
    # Mapping basé sur l'ordre alphabétique (comme LabelEncoder)
    action_mapping = {
        'fermeture': 0,
        'ouverture': 1,
        'ouverture_max': 2,
        'ventilation': 3
    }
    return action_mapping.get(action, 0)  # Par défaut: 0

def prepare_classification_features(temp, hum, position_fenetre=90, df_history=None):
    """Prépare les features pour le modèle de classification (12 features)"""
    # Features de base
    temp_hum_interaction = temp * hum
    temp_hum_ratio = temp / (hum + 1)
    temp_squared = temp ** 2
    hum_squared = hum ** 2
    
    # Features lag (utiliser les valeurs précédentes si disponibles)
    if df_history is not None and len(df_history) > 0:
        temp_lag_1 = df_history['temperature'].iloc[-1] if len(df_history) > 0 else temp
        hum_lag_1 = df_history['humidite'].iloc[-1] if len(df_history) > 0 else hum
        temp_rolling_mean_3 = df_history['temperature'].tail(3).mean() if len(df_history) >= 3 else temp
        hum_rolling_mean_3 = df_history['humidite'].tail(3).mean() if len(df_history) >= 3 else hum
        
        # Encoder l'action précédente si disponible
        if 'action' in df_history.columns and len(df_history) > 0:
            action_lag_1_encoded = encode_action(df_history['action'].iloc[-1])
        else:
            action_lag_1_encoded = 0  # Valeur par défaut
    else:
        temp_lag_1 = temp
        hum_lag_1 = hum
        temp_rolling_mean_3 = temp
        hum_rolling_mean_3 = hum
        action_lag_1_encoded = 0  # Valeur par défaut
    
    # Ordre des features selon ml_classification.py (12 features au total)
    features = np.array([[
        temp, hum, position_fenetre,
        temp_hum_interaction, temp_hum_ratio,
        temp_squared, hum_squared,
        temp_lag_1, hum_lag_1,
        temp_rolling_mean_3, hum_rolling_mean_3,
        action_lag_1_encoded  # 12ème feature
    ]])
    
    return features

# ========== CHARGER LES MODÈLES ML ==========
ml_regression = None
ml_classification = None
ml_disponible = False

try:
    ml_regression = joblib.load('modele_temperature.pkl')
    ml_classification = joblib.load('modele_action.pkl')
    ml_disponible = True
    st.sidebar.success("✅ Modèles ML chargés")
except Exception as e:
    ml_disponible = False
    st.sidebar.warning("⚠️ Modèles ML non disponibles")
    if ml_regression is None:
        st.sidebar.info("💡 Exécutez 'ml_prediction.py' pour créer le modèle de régression")
    if ml_classification is None:
        st.sidebar.info("💡 Exécutez 'ml_classification.py' pour créer le modèle de classification")

# ========== CHARGER LES DONNÉES ==========
try:
    df = pd.read_csv('donnees_iot.csv')
    
    # Nettoyage
    df = df[df['temperature'] != 'NaN']
    df = df[df['temperature'] != 'ERROR']
    df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
    df['humidite'] = pd.to_numeric(df['humidite'], errors='coerce')
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    df = df.dropna()
    df['timestamp_min'] = df['timestamp'] / 60
    
    st.success(f"✅ {len(df)} lignes chargées depuis 'donnees_iot.csv'")
    
    # ========== MÉTRIQUES GLOBALES ==========
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🌡️ Temp. Moyenne", f"{df['temperature'].mean():.1f}°C")
    with col2:
        st.metric("💧 Hum. Moyenne", f"{df['humidite'].mean():.1f}%")
    with col3:
        st.metric("🔺 Temp. Max", f"{df['temperature'].max():.1f}°C")
    with col4:
        st.metric("🔻 Temp. Min", f"{df['temperature'].min():.1f}°C")
    
    # ========== GRAPHIQUE 1 : ÉVOLUTION TEMPORELLE ==========
    st.subheader("📈 Évolution dans le Temps")
    fig1 = make_subplots(specs=[[{"secondary_y": True}]])
    fig1.add_trace(
        go.Scatter(x=df['timestamp_min'], y=df['temperature'], 
                  name="Température", line=dict(color='red', width=2)),
        secondary_y=False
    )
    fig1.add_trace(
        go.Scatter(x=df['timestamp_min'], y=df['humidite'], 
                  name="Humidité", line=dict(color='blue', width=2)),
        secondary_y=True
    )
    fig1.update_xaxes(title_text="Temps (minutes)")
    fig1.update_yaxes(title_text="Température (°C)", secondary_y=False)
    fig1.update_yaxes(title_text="Humidité (%)", secondary_y=True)
    fig1.update_layout(height=500)
    st.plotly_chart(fig1, use_container_width=True)
    
    # ========== GRAPHIQUES 2 & 3 ==========
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("🔗 Corrélation Température-Humidité")
        correlation = df['temperature'].corr(df['humidite'])
        fig2 = px.scatter(
            df, x='temperature', y='humidite',
            color='position_fenetre',
            title=f"Corrélation : {correlation:.3f}",
            labels={'temperature': 'Température (°C)', 'humidite': 'Humidité (%)'},
            color_continuous_scale='RdYlGn'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    with col_right:
        st.subheader("⚙️ Distribution des Actions")
        fig3 = px.pie(
            df, names='action',
            title="Répartition des actions du système"
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    # ========== GRAPHIQUES 4 & 5 : HISTOGRAMMES ==========
    col_hist1, col_hist2 = st.columns(2)
    
    with col_hist1:
        st.subheader("🌡️ Distribution Température")
        fig4 = px.histogram(df, x='temperature', nbins=30, 
                           labels={'temperature': 'Température (°C)'})
        st.plotly_chart(fig4, use_container_width=True)
    
    with col_hist2:
        st.subheader("💧 Distribution Humidité")
        fig5 = px.histogram(df, x='humidite', nbins=30,
                           labels={'humidite': 'Humidité (%)'})
        st.plotly_chart(fig5, use_container_width=True)
    
    # ========== SECTION MACHINE LEARNING ==========
    if ml_disponible:
        st.markdown("---")
        st.header("🤖 Machine Learning - Prédictions Intelligentes")
        
        col_ml1, col_ml2, col_ml3 = st.columns(3)
        
        with col_ml1:
            st.metric("🎯 Précision Température (R²)", "68.8%")
            st.metric("📏 Erreur Moyenne (MAE)", "0.085°C")
        
        with col_ml2:
            st.metric("🤖 Modèle", "Gradient Boosting")
            st.metric("📊 Features", "18 variables")
        
        with col_ml3:
            if len(df) > 5 and ml_classification is not None:
                derniere_temp = df['temperature'].iloc[-1]
                derniere_hum = df['humidite'].iloc[-1]
                derniere_position = df['position_fenetre'].iloc[-1] if 'position_fenetre' in df.columns else 90
                
                # Vérifier si modèle classification existe
                try:
                    features = prepare_classification_features(derniere_temp, derniere_hum, derniere_position, df)
                    action_predite = ml_classification.predict(features)[0]
                    st.metric(
                        "🔮 Action Recommandée (ML)",
                        action_predite.upper(),
                        help="Prédiction basée sur les conditions actuelles"
                    )
                except Exception as e:
                    st.info("Modèle de classification non disponible")
                    st.caption(f"Erreur: {str(e)}")
            elif ml_classification is None:
                st.info("Modèle de classification non disponible")
                st.caption("Exécutez 'ml_classification.py' pour créer le modèle")
        
        # Graphique importance features
        st.subheader("📊 Importance des Variables (ML)")
        feature_importance = pd.DataFrame({
            'Feature': ['Température précédente', 'Temp×Humidité', 'Moyenne mobile', 'Ratio T/H', 'Position fenêtre'],
            'Importance (%)': [95.7, 3.1, 0.6, 0.3, 0.2]
        })
        
        fig_ml = px.bar(
            feature_importance, 
            x='Importance (%)', 
            y='Feature', 
            orientation='h',
            title='Variables les plus importantes pour la prédiction de température',
            color='Importance (%)',
            color_continuous_scale='Blues',
            text='Importance (%)'
        )
        fig_ml.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_ml.update_layout(height=400)
        st.plotly_chart(fig_ml, use_container_width=True)
        
        # Zone de test interactif
        st.subheader("🧪 Testeur de Prédiction Interactif")
        
        col_test1, col_test2, col_test3 = st.columns(3)
        
        with col_test1:
            test_temp = st.slider("Température (°C)", 10, 35, 22, help="Ajustez la température de test")
        
        with col_test2:
            test_hum = st.slider("Humidité (%)", 30, 100, 60, help="Ajustez l'humidité de test")
        
        with col_test3:
            st.write("")  
            st.write("")  
            if st.button("🔮 Prédire l'Action", type="primary"):
                if ml_classification is None:
                    st.error("❌ Modèle de classification non disponible")
                    st.info("💡 Exécutez 'ml_classification.py' pour créer le modèle")
                else:
                    try:
                        test_position = 90  # Valeur par défaut pour le test
                        features = prepare_classification_features(test_temp, test_hum, test_position, df if len(df) > 0 else None)
                        action_pred = ml_classification.predict(features)[0]
                        proba = ml_classification.predict_proba(features)[0]
                        
                        # Icône selon l'action
                        icones = {
                            'ventilation': '🌀',
                            'fermeture': '🔴',
                            'ouverture': '🟢',
                            'ouverture_max': '🟢'
                        }
                        icone = icones.get(action_pred, '⚙️')
                        
                        st.success(f"{icone} Action recommandée : **{action_pred.upper()}**")
                        
                        # Probabilités sous forme de graphique
                        prob_df = pd.DataFrame({
                            'Action': ml_classification.classes_,
                            'Probabilité (%)': proba * 100
                        }).sort_values('Probabilité (%)', ascending=False)
                        
                        fig_prob = px.bar(
                            prob_df, 
                            x='Probabilité (%)', 
                            y='Action',
                            orientation='h',
                            text='Probabilité (%)',
                            color='Probabilité (%)',
                            color_continuous_scale='Greens'
                        )
                        fig_prob.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                        fig_prob.update_layout(height=250, showlegend=False)
                        st.plotly_chart(fig_prob, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Erreur de prédiction : {e}")
                        st.info("💡 Assurez-vous que 'ml_classification.py' a été exécuté")
    
    # ========== STATISTIQUES DÉTAILLÉES ==========
    st.markdown("---")
    st.subheader("📊 Statistiques Détaillées")
    st.dataframe(df[['temperature', 'humidite', 'position_fenetre']].describe(), 
                 use_container_width=True)
    
    # ========== DONNÉES BRUTES ==========
    with st.expander("📋 Voir les données brutes"):
        st.dataframe(df, use_container_width=True)
        
        # Bouton de téléchargement
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Télécharger les données (CSV)",
            data=csv,
            file_name='donnees_iot_export.csv',
            mime='text/csv'
        )
    
except FileNotFoundError:
    st.error("❌ Fichier 'donnees_iot.csv' introuvable")
    st.info("💡 Lancez 'collecte_donnees.py' d'abord pour générer des données")
    
except Exception as e:
    st.error(f"❌ Erreur : {e}")
    st.info("💡 Vérifiez que tous les fichiers sont dans le bon dossier")