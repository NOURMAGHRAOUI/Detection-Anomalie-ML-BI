# dashboard_optimise.py
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Dashboard Maladies Animales",
    page_icon="🐾",
    layout="wide"
)

# Style CSS simplifié
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    .section-title {
        color: #1F2937;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #3B82F6;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Charge les données avec traitement minimal"""
    try:
        df = pd.read_csv("dataset_news_complet.csv", encoding='utf-8')
        
        # Nettoyage de base
        df = df.fillna('Non spécifié')
        
        # Conversion des dates
        if 'date_publication' in df.columns:
            df['date_publication'] = pd.to_datetime(df['date_publication'], errors='coerce', dayfirst=True)
        
        # Conversion numérique
        if 'nb_mots' in df.columns:
            df['nb_mots'] = pd.to_numeric(df['nb_mots'], errors='coerce').fillna(0).astype(int)
        
        return df
    except Exception as e:
        st.error(f"Erreur chargement: {e}")
        return pd.DataFrame()

def create_metrics(df):
    """Crée les métriques principales"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Articles", len(df))
    
    with col2:
        if 'nb_mots' in df.columns:
            avg_words = df['nb_mots'].mean()
            st.metric("Mots moyen", f"{avg_words:.0f}")
    
    with col3:
        if 'langue' in df.columns:
            unique_langs = df['langue'].nunique()
            st.metric("Langues", unique_langs)
    
    with col4:
        if 'maladie' in df.columns:
            unique_diseases = df[df['maladie'] != 'Non spécifiée']['maladie'].nunique()
            st.metric("Maladies", unique_diseases)

def create_disease_analysis(df):
    """Analyse des maladies"""
    if 'maladie' not in df.columns:
        return
    
    st.markdown('<h3 class="section-title">🏥 Analyse des Maladies</h3>', unsafe_allow_html=True)
    
    # Filtrer les maladies non spécifiées
    df_maladies = df[df['maladie'] != 'Non spécifiée'].copy()
    
    if df_maladies.empty:
        st.info("Aucune maladie spécifique détectée")
        return
    
    maladie_counts = df_maladies['maladie'].value_counts().head(15)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = px.bar(
            x=maladie_counts.values,
            y=maladie_counts.index,
            orientation='h',
            title='Top 15 Maladies Détectées',
            labels={'x': 'Nombre d\'articles', 'y': 'Maladie'},
            color=maladie_counts.values,
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.metric("Maladies uniques", maladie_counts.shape[0])
        st.metric("Articles avec maladie", len(df_maladies))
        
        st.write("**Top 5 maladies:**")
        for i, (maladie, count) in enumerate(maladie_counts.head(5).items(), 1):
            st.write(f"{i}. {maladie[:30]}: {count}")

def create_location_analysis(df):
    """Analyse géographique améliorée"""
    if 'lieu' not in df.columns:
        return
    
    st.markdown('<h3 class="section-title">🌍 Analyse Géographique</h3>', unsafe_allow_html=True)
    
    # Filtrer les lieux non spécifiés
    df_lieux = df[df['lieu'] != 'Non spécifié'].copy()
    
    if df_lieux.empty:
        st.info("Aucun lieu spécifique détecté")
        return
    
    lieu_counts = df_lieux['lieu'].value_counts().head(15)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = px.bar(
            x=lieu_counts.values,
            y=lieu_counts.index,
            orientation='h',
            title='Top 15 Lieux Mentionnés',
            labels={'x': 'Nombre d\'articles', 'y': 'Lieu'},
            color=lieu_counts.values,
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.metric("Lieux uniques", lieu_counts.shape[0])
        st.metric("Articles avec lieu", len(df_lieux))
        
        st.write("**Top 5 lieux:**")
        for i, (lieu, count) in enumerate(lieu_counts.head(5).items(), 1):
            st.write(f"{i}. {lieu[:30]}: {count}")

def create_temporal_analysis(df):
    """Analyse temporelle"""
    if 'date_publication' not in df.columns:
        return
    
    st.markdown('<h3 class="section-title">⏰ Évolution Temporelle</h3>', unsafe_allow_html=True)
    
    df_time = df.dropna(subset=['date_publication']).copy()
    
    if df_time.empty:
        st.info("Aucune date disponible")
        return
    
    # Agrégation mensuelle
    df_time['mois_annee'] = df_time['date_publication'].dt.to_period('M').astype(str)
    monthly_counts = df_time.groupby('mois_annee').size().reset_index()
    monthly_counts.columns = ['mois', 'count']
    
    fig = px.line(
        monthly_counts,
        x='mois',
        y='count',
        title='Évolution Mensuelle des Publications',
        markers=True
    )
    fig.update_layout(height=400, xaxis_title='Mois', yaxis_title='Nombre d\'articles')
    st.plotly_chart(fig, use_container_width=True)

def create_language_analysis(df):
    """Analyse linguistique"""
    if 'langue' not in df.columns:
        return
    
    st.markdown('<h3 class="section-title">🌐 Analyse Linguistique</h3>', unsafe_allow_html=True)
    
    langue_counts = df['langue'].value_counts()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_bar = px.bar(
            x=langue_counts.values,
            y=langue_counts.index,
            orientation='h',
            title='Distribution des Langues',
            labels={'x': 'Nombre d\'articles', 'y': 'Langue'}
        )
        fig_bar.update_layout(height=300)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col2:
        fig_pie = px.pie(
            values=langue_counts.values,
            names=langue_counts.index,
            title='Répartition par Langue',
            hole=0.3
        )
        fig_pie.update_layout(height=300)
        st.plotly_chart(fig_pie, use_container_width=True)

def create_source_analysis(df):
    """Analyse des sources"""
    if 'source_type' not in df.columns:
        return
    
    st.markdown('<h3 class="section-title">📰 Analyse des Sources</h3>', unsafe_allow_html=True)
    
    source_counts = df['source_type'].value_counts()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = px.bar(
            x=source_counts.values,
            y=source_counts.index,
            orientation='h',
            title='Types de Sources',
            labels={'x': 'Nombre d\'articles', 'y': 'Type de source'},
            color=source_counts.values,
            color_continuous_scale='Greens'
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.metric("Types de sources", source_counts.shape[0])
        
        st.write("**Répartition:**")
        for source, count in source_counts.items():
            percentage = (count / len(df)) * 100
            st.write(f"- {source}: {count} ({percentage:.1f}%)")

def main():
    st.markdown('<h1 class="main-header">🐾 DASHBOARD MALADIES ANIMALES</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center;">Analyse des articles sur les maladies animales</p>', unsafe_allow_html=True)
    
    # Charger les données
    df = load_data()
    
    if df.empty:
        st.error("Aucune donnée disponible. Veuillez exécuter bi.py d'abord.")
        return
    
    # Métriques globales
    create_metrics(df)
    
    # Onglets pour différentes analyses
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🏥 Maladies", 
        "🌍 Géographie", 
        "⏰ Temporalité",
        "🌐 Langues",
        "📰 Sources",
        "📋 Données"
    ])
    
    with tab1:
        create_disease_analysis(df)
    
    with tab2:
        create_location_analysis(df)
    
    with tab3:
        create_temporal_analysis(df)
    
    with tab4:
        create_language_analysis(df)
    
    with tab5:
        create_source_analysis(df)
    
    with tab6:
        st.markdown('<h3 class="section-title">📋 Données Complètes</h3>', unsafe_allow_html=True)
        
        if not df.empty:
            # Option pour choisir quelles colonnes afficher
            with st.expander("🔧 Options d'affichage", expanded=False):
                all_columns = list(df.columns)
                selected_columns = st.multiselect(
                    "Sélectionnez les colonnes à afficher",
                    options=all_columns,
                    default=all_columns,
                    help="Par défaut, toutes les colonnes sont affichées"
                )
            
            # Afficher le dataframe avec les colonnes sélectionnées
            if selected_columns:
                st.dataframe(
                    df[selected_columns],
                    height=500,
                    use_container_width=True
                )
                
                # Statistiques rapides
                st.write(f"**Affichage de {len(selected_columns)} colonnes sur {len(all_columns)} disponibles**")
                
                # Export avec les colonnes sélectionnées
                csv_data = df[selected_columns].to_csv(index=False, encoding='utf-8')
                st.download_button(
                    label=f"📥 Télécharger ({len(selected_columns)} colonnes)",
                    data=csv_data,
                    file_name=f"maladies_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )
            else:
                st.warning("Veuillez sélectionner au moins une colonne à afficher")
        else:
            st.info("Aucune donnée disponible pour l'affichage")

if __name__ == "__main__":
    main()