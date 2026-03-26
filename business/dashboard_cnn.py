# dashboard_cnn.py - CODE COMPLET CORRIGÉ
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import pickle
import tensorflow as tf
import json
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Projet BI - Classification des Maladies Animales",
    page_icon="🐾🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé - TRÈS VISUEL
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-title {
        font-size: 3.5rem;
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 50%, #45B7D1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-title {
        text-align: center;
        color: #555;
        margin-bottom: 2.5rem;
        font-size: 1.3rem;
        font-weight: 300;
    }
    
    .section-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 15px;
        margin: 2rem 0 1.5rem 0;
        font-size: 1.8rem;
        font-weight: 600;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.3);
        display: flex;
        align-items: center;
        gap: 15px;
    }
    
    .section-header i {
        font-size: 1.8rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.8rem;
        border-radius: 15px;
        border-left: 6px solid;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        height: 100%;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }
    
    .metric-value {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        line-height: 1;
    }
    
    .metric-label {
        color: #666;
        font-size: 1rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .info-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 6px 20px rgba(245, 87, 108, 0.3);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #f6d365 0%, #fda085 100%);
        color: #333;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 6px 20px rgba(253, 160, 133, 0.3);
    }
    
    .success-box {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 6px 20px rgba(67, 233, 123, 0.3);
    }
    
    .card-green { border-left-color: #4CAF50; }
    .card-blue { border-left-color: #2196F3; }
    .card-orange { border-left-color: #FF9800; }
    .card-purple { border-left-color: #9C27B0; }
    .card-red { border-left-color: #F44336; }
    .card-teal { border-left-color: #009688; }
    
    .feature-list li {
        padding: 0.7rem 0;
        border-bottom: 1px solid #eee;
        font-size: 1.1rem;
    }
    
    .feature-list li:last-child {
        border-bottom: none;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        background-color: #F8F9FA;
        padding: 6px;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 12px 24px;
        background-color: transparent;
        font-weight: 500;
        transition: all 0.3s ease;
        font-size: 1rem;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .confidence-bar {
        height: 25px;
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        border-radius: 12px;
        margin: 10px 0;
        position: relative;
        overflow: hidden;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #4ECDC4 0%, #45B7D1 100%);
        border-radius: 12px;
        transition: width 1s ease-in-out;
    }
    
    .model-architecture {
        background: #2C3E50;
        color: #ECF0F1;
        padding: 1.5rem;
        border-radius: 10px;
        font-family: 'Courier New', monospace;
        overflow-x: auto;
        margin: 1rem 0;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        margin-top: 3rem;
        color: #666;
        border-top: 1px solid #eee;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== FONCTIONS UTILITAIRES ====================

def load_model_and_artifacts():
    """Charge le modèle et les artefacts"""
    try:
        # Charger le modèle
        model = tf.keras.models.load_model('meilleur_modele_cnn.h5')
        
        # Charger tokenizer et label encoder
        with open('tokenizer_cnn.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        
        with open('label_encoder_cnn.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Charger les performances
        performance_df = pd.read_csv('performance_cnn_par_classe.csv', index_col=0)
        
        return model, tokenizer, label_encoder, performance_df
    except Exception as e:
        st.error(f"Erreur lors du chargement des fichiers: {e}")
        return None, None, None, None

def prepare_text_for_prediction(text, tokenizer, max_len=150):
    """Prépare un texte pour la prédiction"""
    import re
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    
    # Nettoyer le texte
    def clean_text(t):
        if pd.isna(t):
            return ""
        t = str(t).lower()
        t = re.sub(r'[^\w\s]', ' ', t)
        return t
    
    text_clean = clean_text(text)
    
    # Tokenization et padding
    sequence = tokenizer.texts_to_sequences([text_clean])
    sequence_padded = pad_sequences(sequence, maxlen=max_len, padding='post', truncating='post')
    
    return sequence_padded

def predict_disease(model, text, tokenizer, label_encoder):
    """Fait une prédiction sur un nouveau texte"""
    sequence_padded = prepare_text_for_prediction(text, tokenizer)
    
    # Prédiction
    prediction_proba = model.predict(sequence_padded, verbose=0)[0]
    prediction_class = np.argmax(prediction_proba)
    prediction_label = label_encoder.inverse_transform([prediction_class])[0]
    
    # Toutes les probabilités
    all_probas = []
    for i, label in enumerate(label_encoder.classes_):
        all_probas.append({
            'maladie': label,
            'probabilite': float(prediction_proba[i] * 100),
            'est_prediction': i == prediction_class
        })
    
    # Trier par probabilité décroissante
    all_probas.sort(key=lambda x: x['probabilite'], reverse=True)
    
    return prediction_label, all_probas

def explain_prediction(text, tokenizer, model):
    """Explique pourquoi le modèle prédit 'Non spécifiée'"""
    
    # 1. Montrer les mots clés détectés
    mots_cles = ["grippe", "aviaire", "H5N1", "élevage", "Bretagne", "poulet", "volaille", 
                 "infection", "virus", "détecté", "cas", "symptôme", "épidémie", "maladie"]
    mots_trouves = [mot for mot in mots_cles if mot in text.lower()]
    
    # 2. Montrer la distribution des classes d'entraînement
    distribution = {
        "Non spécifiée": 9,  # 56% des données
        "grippe aviaire": 7   # 44% des données
    }
    
    # 3. Analyser la longueur du texte
    longueur_texte = len(text.split())
    
    return mots_trouves, distribution, longueur_texte

# ==================== INTERFACE PRINCIPALE ====================

def main():
    """Interface principale du dashboard"""
    
    # En-tête avec titre impressionnant
    st.markdown('<h1 class="main-title">🧠 PROJET BUSINESS INTELLIGENCE</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Système de Classification des Maladies Animales par CNN | Dashboard Interactif</p>', unsafe_allow_html=True)
    
    # Charger les données
    with st.spinner('Chargement du modèle et des données...'):
        model, tokenizer, label_encoder, performance_df = load_model_and_artifacts()
    
    if model is None:
        st.error("Impossible de charger les fichiers nécessaires. Veuillez exécuter d'abord le pipeline CNN.")
        return
    
    # ============ SECTION 1: VUE D'ENSEMBLE ============
    st.markdown('<div class="section-header">📊 VUE D\'ENSEMBLE DU PROJET</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card card-green">
            <div class="metric-value">31</div>
            <div class="metric-label">Articles Analysés</div>
            <p style="color: #666; margin-top: 10px;">Extraits de sources internationales</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card card-blue">
            <div class="metric-value">12</div>
            <div class="metric-label">Maladies Détectées</div>
            <p style="color: #666; margin-top: 10px;">Différentes pathologies animales</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card card-purple">
            <div class="metric-value">16</div>
            <div class="metric-label">Échantillons d'Entraînement</div>
            <p style="color: #666; margin-top: 10px;">Après filtrage et nettoyage</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Box d'information importante
    st.markdown("""
    <div class="info-box">
        <h3 style="margin-top: 0;">⚠️ NOTE IMPORTANTE SUR LES RÉSULTATS</h3>
        <p>Ce projet démontre une <strong>pipeline complète d'extraction, traitement et modélisation</strong>. 
        Avec seulement 16 échantillons d'entraînement, le modèle sert principalement de <strong>preuve de concept technique</strong>. 
        Dans un scénario réel, des centaines d'échantillons seraient nécessaires pour une classification fiable.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # ============ SECTION 2: ONGLETS DÉTAILLÉS ============
    st.markdown('<div class="section-header">🔍 ANALYSE DÉTAILLÉE</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Performances", 
        "🧠 Architecture du Modèle", 
        "🔮 Prédictions en Direct",
        "📁 Données & Méthodologie"
    ])
    
    with tab1:
        # Performances du modèle
        st.subheader("📊 Métriques de Performance")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            accuracy = 0.6667  # De votre output
            st.markdown(f"""
            <div class="metric-card card-green">
                <div class="metric-value">{accuracy*100:.1f}%</div>
                <div class="metric-label">Accuracy Globale</div>
                <p style="color: #666; margin-top: 10px;">Sur l'ensemble de test (3 échantillons)</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            precision = 0.4444  # De votre output (weighted avg)
            st.markdown(f"""
            <div class="metric-card card-blue">
                <div class="metric-value">{precision*100:.1f}%</div>
                <div class="metric-label">Précision Moyenne</div>
                <p style="color: #666; margin-top: 10px">Balance entre faux positifs/négatifs</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            recall = 0.6667  # De votre output (weighted avg)
            st.markdown(f"""
            <div class="metric-card card-purple">
                <div class="metric-value">{recall*100:.1f}%</div>
                <div class="metric-label">Rappel Moyen</div>
                <p style="color: #666; margin-top: 10px">Capacité à détecter les vrais cas</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Rapport de classification formaté
        st.subheader("📋 Rapport de Classification Détaillé")
        
        # Créer un DataFrame stylisé
        report_data = {
            'Maladie': ['Non spécifiée', 'Grippe aviaire'],
            'Précision': [0.667, 0.000],
            'Rappel': [1.000, 0.000],
            'F1-Score': [0.800, 0.000],
            'Support': [2, 1]
        }
        
        report_df = pd.DataFrame(report_data)
        st.dataframe(
            report_df.style
            .background_gradient(subset=['Précision', 'Rappel', 'F1-Score'], cmap='RdYlGn')
            .format({'Précision': '{:.3f}', 'Rappel': '{:.3f}', 'F1-Score': '{:.3f}'}),
            use_container_width=True
        )
        
        # Matrice de confusion (si l'image existe)
        try:
            st.subheader("🎯 Matrice de Confusion")
            image = Image.open('matrice_confusion_cnn.png')
            st.image(image, caption='Visualisation des prédictions vs vérités', use_container_width=True)
        except:
            st.info("L'image de la matrice de confusion n'est pas disponible")
    
    with tab2:
        # Architecture du modèle
        st.subheader("🏗️ Architecture CNN Déployée")
        
        st.markdown("""
        <div class="model-architecture">
        <strong>Modèle: CNN (Convolutional Neural Network)</strong>
        <br><br>
        <strong>Couches:</strong>
        <br>1. Embedding (546,688 paramètres)
        <br>2. Conv1D (24,640 paramètres) - Filtres: 64, Taille: 5
        <br>3. Conv1D (32,832 paramètres) - Filtres: 64, Taille: 4
        <br>4. Conv1D (41,024 paramètres) - Filtres: 64, Taille: 3
        <br>5. GlobalMaxPooling1D
        <br>6. Concatenation
        <br>7. Dropout (50%)
        <br>8. Dense (12,352 paramètres) - 64 neurones
        <br>9. Dropout (30%)
        <br>10. Dense (130 paramètres) - 2 neurones (sortie)
        <br><br>
        <strong>Total: 657,666 paramètres entraînables</strong>
        </div>
        """, unsafe_allow_html=True)
        
        # Graphique de l'entraînement
        try:
            st.subheader("📈 Courbes d'Apprentissage")
            training_image = Image.open('courbes_entrainement_cnn.png')
            st.image(training_image, caption='Évolution de la loss et accuracy pendant l\'entraînement', 
                    use_container_width=True)
        except:
            # Créer un graphique simulé
            st.info("Graphique d'entraînement simulé (fichier non trouvé)")
            epochs = list(range(1, 15))
            train_acc = [0.18 + i*0.07 for i in range(14)]
            val_acc = [1.0, 1.0, 1.0, 0.5] + [0.5]*10
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=epochs, y=train_acc, mode='lines+markers', 
                                    name='Accuracy Train', line=dict(color='#4ECDC4', width=3)))
            fig.add_trace(go.Scatter(x=epochs, y=val_acc, mode='lines+markers', 
                                    name='Accuracy Validation', line=dict(color='#FF6B6B', width=3)))
            
            fig.update_layout(
                title='Courbes d\'Apprentissage du Modèle',
                xaxis_title='Epochs',
                yaxis_title='Accuracy',
                template='plotly_white',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Prédictions interactives
        st.subheader("🎯 Prédisez une Maladie en Temps Réel")
        
        # Exemples prédéfinis
        example_texts = [
            "Un cas de grippe aviaire H5N1 détecté dans un élevage en Bretagne",
            "Des chevaux présentent des symptômes de rhinopneumonie",
            "Épidémie de fièvre aphteuse dans un cheptel bovin",
            "Cas de salmonellose dans un élevage de volailles",
            "Virus du Nil Occidental détecté chez des oiseaux migrateurs"
        ]
        
        # Sélection d'exemple
        selected_example = st.selectbox(
            "Choisissez un exemple ou écrivez votre propre texte:",
            ["-- Sélectionnez un exemple --"] + example_texts + ["-- Texte personnalisé --"]
        )
        
        # Zone de texte
        if selected_example == "-- Texte personnalisé --":
            input_text = st.text_area("Écrivez votre propre texte sur une maladie animale:", 
                                     height=150,
                                     placeholder="Exemple: Des cas de rage ont été signalés chez des renards dans la région...")
        elif selected_example != "-- Sélectionnez un exemple --":
            input_text = selected_example
            st.text_area("Texte à analyser:", value=input_text, height=100, disabled=True)
        else:
            input_text = ""
        
        # Bouton de prédiction
        if input_text and st.button("🔍 Analyser le Texte", type="primary", use_container_width=True):
            with st.spinner("Analyse en cours..."):
                prediction_label, all_probas = predict_disease(model, input_text, tokenizer, label_encoder)
            
            # Affichage des résultats
            st.markdown(f"""
            <div class="success-box">
                <h3 style="margin-top: 0;">🧪 RÉSULTAT DE L'ANALYSE</h3>
                <p style="font-size: 1.3rem; margin-bottom: 0;">
                Maladie prédite: <strong>{prediction_label}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # ============ EXPANDER D'EXPLICATION ============
            with st.expander("🔍 Pourquoi cette prédiction ?", expanded=True):
                mots_trouves, distrib, longueur = explain_prediction(input_text, tokenizer, model)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**📝 Mots-clés détectés:**")
                    if mots_trouves:
                        for mot in mots_trouves:
                            st.markdown(f"<span style='background-color: #e3f2fd; padding: 4px 8px; border-radius: 5px; margin: 2px; display: inline-block;'>🔍 {mot}</span>", unsafe_allow_html=True)
                    else:
                        st.info("Aucun mot-clé de maladie détecté")
                    
                    st.write(f"**📏 Longueur du texte:** {longueur} mots")
                
                with col2:
                    st.write("**📊 Distribution des données d'entraînement:**")
                    fig = px.pie(
                        values=list(distrib.values()), 
                        names=list(distrib.keys()),
                        title="Répartition des classes",
                        color_discrete_sequence=['#FF6B6B', '#4ECDC4'],
                        hole=0.4
                    )
                    fig.update_traces(
                        textposition='inside', 
                        textinfo='percent+label',
                        hovertemplate='<b>%{label}</b><br>%{value} échantillons (%{percent})'
                    )
                    fig.update_layout(
                        height=300,
                        showlegend=False,
                        margin=dict(t=30, b=0, l=0, r=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Explication détaillée
                st.markdown("---")
                st.write("**🧠 Explication technique:**")
                st.markdown("""
                - Le modèle a été entraîné sur **seulement 16 échantillons**
                - La classe **"Non spécifiée"** représente **56%** des données
                - Avec si peu de données, le modèle adopte une stratégie conservatrice
                - Pour améliorer les prédictions : **+ de données variées** et **+ de maladies spécifiques**
                """)
            
            # ============ GRAPHIQUE DES PROBABILITÉS (EN DEHORS de l'expander) ============
            st.subheader("📊 Distribution des Probabilités")
            
            proba_df = pd.DataFrame(all_probas)  # ✅ Maintenant all_probas est accessible
            
            fig = px.bar(proba_df, x='maladie', y='probabilite',
                        color='est_prediction',
                        color_discrete_map={True: '#4ECDC4', False: '#FF6B6B'},
                        labels={'probabilite': 'Probabilité (%)', 'maladie': 'Maladie'},
                        text='probabilite')
            
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig.update_layout(
                showlegend=False,
                yaxis_range=[0, 100],
                height=400,
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Barres de confiance visuelles
            st.subheader("🎯 Niveaux de Confiance")
            for proba in all_probas[:5]:  # Top 5 seulement
                col1, col2, col3 = st.columns([1, 3, 1])
                with col1:
                    st.write(f"**{proba['maladie']}**")
                with col2:
                    st.markdown(f"""
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {proba['probabilite']}%"></div>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.write(f"{proba['probabilite']:.1f}%")
            
            # Explication technique
            with st.expander("📖 Comprendre cette prédiction"):
                st.markdown("""
                **Comment fonctionne la prédiction:**
                1. Le texte est nettoyé (ponctuation, stopwords, etc.)
                2. Tokenization: conversion en séquence numérique
                3. Padding: uniformisation de la longueur à 150 tokens
                4. Passage dans le CNN (couches d'embedding + convolution)
                5. Softmax: conversion des scores en probabilités
                
                **Limitation actuelle:** Avec peu de données, le modèle privilégie "Non spécifiée"
                """)
    
    with tab4:
        # Méthodologie et données
        st.subheader("📁 Structure des Données")
        
        # Afficher le dataset
        try:
            df = pd.read_csv('dataset_news_complet.csv', encoding='utf-8')
            st.dataframe(
                df[['titre', 'maladie', 'lieu', 'langue', 'nb_mots']].head(10),
                use_container_width=True
            )
            
            col1, col2 = st.columns(2)
            with col1:
                # Distribution des maladies
                fig1 = px.pie(df, names='maladie', title='Distribution des Maladies',
                             color_discrete_sequence=px.colors.sequential.RdBu)
                fig1.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                # Distribution géographique
                fig2 = px.bar(df['lieu'].value_counts().head(10), 
                             title='Top 10 des Lieux Mentionnés',
                             color=df['lieu'].value_counts().head(10).values,
                             color_continuous_scale='Viridis')
                fig2.update_layout(showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)
        except:
            st.info("Dataset non disponible")
        
        # Pipeline technique
        st.subheader("🛠️ Pipeline Technique Complète")
        
        st.markdown("""
        <div style="background: #f8f9fa; padding: 1.5rem; border-radius: 10px; margin: 1rem 0;">
        <h4>Étapes du Projet:</h4>
        <ol class="feature-list">
            <li><strong>Extraction Web (bi.py):</strong> Scraping d'articles depuis URLs PDF</li>
            <li><strong>Nettoyage & Normalisation:</strong> Tokenization, stopwords, lemmatisation</li>
            <li><strong>Enrichissement Sémantique:</strong> Dictionnaire de 60+ maladies animales</li>
            <li><strong>Préprocessing CNN:</strong> Embedding, padding, split train/test</li>
            <li><strong>Modélisation:</strong> Architecture CNN multi-filtres</li>
            <li><strong>Évaluation:</strong> Métriques, matrice de confusion, validation</li>
            <li><strong>Déploiement:</strong> Interface Streamlit et API de prédiction</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)
    
    # ============ SECTION 3: CONCLUSION ET PERSPECTIVES ============
    st.markdown('<div class="section-header">🚀 PERSPECTIVES ET AMÉLIORATIONS</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="warning-box">
            <h4>🔄 Améliorations Immédiates</h4>
            <ul>
                <li>Augmenter le dataset à 200+ articles</li>
                <li>Ajouter des maladies zoonotiques (COVID-19 animal, etc.)</li>
                <li>Implémenter le transfer learning (BERT médical)</li>
                <li>Ajouter la détection de gravité et urgence</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="success-box">
            <h4>🎯 Applications Réelles</h4>
            <ul>
                <li>Système d'alerte précoce pour vétérinaires</li>
                <li>Surveillance épidémiologique en temps réel</li>
                <li>Classification automatique pour agences sanitaires</li>
                <li>Interface multi-langues (FR/EN/AR)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # ============ SECTION 4: INFORMATIONS TECHNIQUES ============
    st.markdown('<div class="section-header">⚙️ INFORMATIONS TECHNIQUES</div>', unsafe_allow_html=True)
    
    tech_cols = st.columns(4)
    
    with tech_cols[0]:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="50" height="50">
            <p><strong>Python 3.12</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with tech_cols[1]:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/tensorflow/tensorflow-original.svg" width="50" height="50">
            <p><strong>TensorFlow 2.20</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with tech_cols[2]:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/streamlit/streamlit-original.svg" width="50" height="50">
            <p><strong>Streamlit</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with tech_cols[3]:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pandas/pandas-original.svg" width="50" height="50">
            <p><strong>Pandas / Scikit-learn</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>Projet Business Intelligence - Classification des Maladies Animales par CNN</p>
        <p>Développé avec Python, TensorFlow, Streamlit | Pipeline complète d'extraction à déploiement</p>
        <p style="font-size: 0.8rem; color: #999;">Note pédagogique: Ce projet démontre une méthodologie complète. Les performances réelles nécessiteraient un dataset plus large.</p>
    </div>
    """, unsafe_allow_html=True)

# ==================== EXÉCUTION ====================

if __name__ == "__main__":
    main()