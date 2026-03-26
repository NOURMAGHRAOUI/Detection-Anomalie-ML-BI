# cnn_maladies_animales.py
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Télécharger les ressources NLTK si nécessaire
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')
    nltk.download('stopwords')

# ==================== 1. CHARGEMENT ET PRÉPARATION DES DONNÉES ====================

def charger_et_preparer_donnees(fichier_csv='dataset_news_complet.csv'):
    """
    Charge et prépare le dataset pour l'entraînement CNN
    """
    print("📊 Chargement des données...")
    df = pd.read_csv(fichier_csv, encoding='utf-8')
    
    # Afficher les premières lignes et informations
    print(f"Shape du dataset: {df.shape}")
    print(f"\nColonnes disponibles: {list(df.columns)}")
    print(f"\nExemple de données:")
    print(df[['titre', 'maladie', 'lieu']].head())
    
    # Distribution des maladies
    print(f"\n📈 Distribution des maladies:")
    distribution_maladies = df['maladie'].value_counts()
    print(distribution_maladies)
    
    # Filtrer les données pour l'entraînement
    # Garder uniquement les maladies avec un minimum d'occurrences
    min_occurrences = 5
    maladies_frequentes = distribution_maladies[distribution_maladies >= min_occurrences].index
    df_filtre = df[df['maladie'].isin(maladies_frequentes)].copy()
    
    print(f"\n🔍 Après filtrage (min {min_occurrences} occurrences):")
    print(f"Nombre d'articles: {len(df_filtre)}")
    print(f"Nombre de maladies uniques: {df_filtre['maladie'].nunique()}")
    
    return df_filtre

def nettoyer_texte(texte):
    """
    Nettoie et prépare le texte pour l'entraînement
    """
    if pd.isna(texte):
        return ""
    
    # Convertir en minuscules
    texte = str(texte).lower()
    
    # Supprimer les URLs
    texte = re.sub(r'http\S+|www\S+|https\S+', '', texte, flags=re.MULTILINE)
    
    # Supprimer les mentions et hashtags
    texte = re.sub(r'@\w+|#\w+', '', texte)
    
    # Supprimer la ponctuation et chiffres
    texte = re.sub(r'[^\w\s]', ' ', texte)
    texte = re.sub(r'\d+', '', texte)
    
    # Tokenization
    tokens = word_tokenize(texte)
    
    # Supprimer les stopwords
    stop_words = set(stopwords.words(['french', 'english']))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    return ' '.join(tokens)

def preparer_textes_et_labels(df, colonne_texte='contenu_textuel', colonne_label='maladie'):
    """
    Prépare les textes et les labels pour l'entraînement
    """
    print("\n🧹 Nettoyage des textes...")
    
    # Combiner titre et contenu pour plus d'information
    df['texte_complet'] = df['titre'].fillna('') + ' ' + df[colonne_texte].fillna('')
    
    # Nettoyer les textes
    df['texte_nettoye'] = df['texte_complet'].apply(nettoyer_texte)
    
    # Supprimer les textes trop courts
    longueurs = df['texte_nettoye'].apply(len)
    df = df[longueurs > 50].copy()
    
    # Préparer les textes et labels
    textes = df['texte_nettoye'].tolist()
    labels = df[colonne_label].tolist()
    
    print(f"Nombre de textes après nettoyage: {len(textes)}")
    print(f"Longueur moyenne des textes: {np.mean(longueurs):.0f} caractères")
    
    return textes, labels, df

# ==================== 2. PRÉPROCESSING POUR CNN ====================

def preparer_donnees_cnn(textes, labels, max_words=10000, max_len=200):
    """
    Prépare les données pour l'entraînement CNN
    """
    print("\n🔧 Préparation des données pour CNN...")
    
    # Encoder les labels
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)
    
    print(f"Nombre de classes: {num_classes}")
    print(f"Classes: {label_encoder.classes_}")
    
    # Tokenization des textes
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(textes)
    
    # Convertir les textes en séquences
    sequences = tokenizer.texts_to_sequences(textes)
    
    # Padding des séquences
    sequences_padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
    
    print(f"Taille du vocabulaire: {len(tokenizer.word_index)}")
    print(f"Shape des données d'entrée: {sequences_padded.shape}")
    print(f"Shape des labels: {labels_encoded.shape}")
    
    return sequences_padded, labels_encoded, tokenizer, label_encoder, num_classes

# ==================== 3. ARCHITECTURE DU MODÈLE CNN ====================

def creer_modele_cnn(vocab_size, max_len, num_classes, embedding_dim=128):
    """
    Crée un modèle CNN pour la classification de texte
    """
    print("\n🧠 Création du modèle CNN...")
    
    model = Sequential([
        # Couche d'embedding
        Embedding(input_dim=vocab_size + 1,  # +1 pour le token OOV
                  output_dim=embedding_dim,
                  input_length=max_len),
        
        # Première couche de convolution
        Conv1D(filters=128, kernel_size=5, activation='relu', padding='same'),
        GlobalMaxPooling1D(),
        Dropout(0.5),
        
        # Deuxième couche de convolution
        Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
        GlobalMaxPooling1D(),
        Dropout(0.5),
        
        # Couches denses
        Dense(64, activation='relu'),
        Dropout(0.3),
        
        # Couche de sortie
        Dense(num_classes, activation='softmax')
    ])
    
    # Compiler le modèle
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model

def creer_modele_cnn_simple(vocab_size, max_len, num_classes):
    """
    Crée un modèle CNN TRÈS simple pour les petits datasets.
    """
    print("\n🧠 Création d'un modèle CNN simplifié...")
    
    model = tf.keras.Sequential([
        # Couche d'embedding
        tf.keras.layers.Embedding(input_dim=vocab_size + 1, output_dim=16, input_length=max_len),
        # Une seule couche de convolution avec très peu de filtres
        tf.keras.layers.Conv1D(filters=8, kernel_size=3, activation='relu'),
        tf.keras.layers.GlobalMaxPooling1D(),
        # Une petite couche dense
        tf.keras.layers.Dense(8, activation='relu'),
        # Couche de sortie
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compiler le modèle
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model
# ==================== 4. ENTRAÎNEMENT ET ÉVALUATION ====================

def entrainer_modele(model, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
    """
    Entraîne le modèle CNN
    """
    print("\n🚀 Entraînement du modèle...")
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    model_checkpoint = ModelCheckpoint(
        'meilleur_modele_cnn.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Entraînement
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, model_checkpoint],
        verbose=1
    )
    
    return history

def evaluer_modele(model, X_test, y_test, label_encoder):
    """
    Évalue les performances du modèle
    """
    print("\n📊 Évaluation du modèle...")
    
    # Prédictions
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Métriques
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    # Rapport de classification détaillé
    print("\n📋 Rapport de classification:")
    print(classification_report(
        y_test, 
        y_pred, 
        target_names=label_encoder.classes_
    ))
    
    # Matrice de confusion
    print("📈 Matrice de confusion:")
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title('Matrice de Confusion')
    plt.xlabel('Prédictions')
    plt.ylabel('Vraies étiquettes')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('matrice_confusion_cnn.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return y_pred, accuracy

def visualiser_entrainement(history):
    """
    Visualise les courbes d'apprentissage
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Courbe d'accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Accuracy pendant l\'entraînement')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Courbe de loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Loss pendant l\'entraînement')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('courbes_entrainement_cnn.png', dpi=300, bbox_inches='tight')
    plt.show()

# ==================== 5. PRÉDICTION SUR NOUVEAUX TEXTES ====================

def preparer_nouveau_texte(texte, tokenizer, max_len):
    """
    Prépare un nouveau texte pour la prédiction
    """
    # Nettoyer le texte
    texte_nettoye = nettoyer_texte(texte)
    
    # Convertir en séquence
    sequence = tokenizer.texts_to_sequences([texte_nettoye])
    
    # Padding
    sequence_padded = pad_sequences(sequence, maxlen=max_len, padding='post', truncating='post')
    
    return sequence_padded

def predire_maladie(model, texte, tokenizer, label_encoder, max_len):
    """
    Prédit la maladie d'un nouveau texte
    """
    # Préparer le texte
    texte_prepare = preparer_nouveau_texte(texte, tokenizer, max_len)
    
    # Prédiction
    prediction_proba = model.predict(texte_prepare)[0]
    prediction_classe = np.argmax(prediction_proba)
    prediction_label = label_encoder.inverse_transform([prediction_classe])[0]
    
    # Top 3 prédictions
    top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
    top_3_labels = label_encoder.inverse_transform(top_3_indices)
    top_3_probas = prediction_proba[top_3_indices]
    
    return prediction_label, top_3_labels, top_3_probas

def demo_prediction(model, tokenizer, label_encoder, max_len):
    """
    Démo de prédiction sur des exemples
    """
    print("\n🔮 Démo de prédiction...")
    
    exemples = [
        "Un cas de grippe aviaire H5N1 a été détecté dans un élevage de poulets en Bretagne.",
        "Des chevaux présentent des symptômes de rhinopneumonie dans un centre équestre.",
        "Une épidémie de fièvre aphteuse touche les bovins dans la région.",
        "Des chiens ont été diagnostiqués avec la maladie de carré.",
        "Des cas de salmonellose ont été signalés dans un élevage de volailles."
    ]
    
    for i, exemple in enumerate(exemples, 1):
        print(f"\n--- Exemple {i} ---")
        print(f"Texte: {exemple}")
        
        prediction, top_3_labels, top_3_probas = predire_maladie(
            model, exemple, tokenizer, label_encoder, max_len
        )
        
        print(f"Maladie prédite: {prediction} ({top_3_probas[0]:.2%})")
        print(f"Top 3 prédictions:")
        for label, proba in zip(top_3_labels, top_3_probas):
            print(f"  - {label}: {proba:.2%}")

# ==================== 6. ANALYSE DES RÉSULTATS ====================

def analyser_resultats(model, X_test, y_test, label_encoder, tokenizer, max_len):
    """
    Analyse détaillée des résultats
    """
    print("\n🔍 Analyse détaillée des résultats...")
    
    # Prédictions
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Créer un DataFrame pour l'analyse
    df_analyse = pd.DataFrame({
        'vrai_label': label_encoder.inverse_transform(y_test),
        'pred_label': label_encoder.inverse_transform(y_pred),
        'confiance_max': np.max(y_pred_proba, axis=1)
    })
    
    # Analyse par classe
    print("\n📊 Performance par classe:")
    class_report = classification_report(y_test, y_pred, 
                                        target_names=label_encoder.classes_,
                                        output_dict=True)
    
    df_performance = pd.DataFrame(class_report).transpose()
    print(df_performance.round(4))
    
    # Sauvegarder les résultats
    df_performance.to_csv('performance_cnn_par_classe.csv', encoding='utf-8')
    print("\n✅ Performance par classe sauvegardée dans 'performance_cnn_par_classe.csv'")
    
    # Exemples d'erreurs
    erreurs = df_analyse[df_analyse['vrai_label'] != df_analyse['pred_label']]
    print(f"\n❌ Nombre d'erreurs: {len(erreurs)}/{len(df_analyse)} ({(len(erreurs)/len(df_analyse)*100):.1f}%)")
    
    if len(erreurs) > 0:
        print("\nExemples d'erreurs:")
        for idx, row in erreurs.head(10).iterrows():
            print(f"  Vrai: {row['vrai_label']} → Prédit: {row['pred_label']} (confiance: {row['confiance_max']:.2%})")
    
    return df_analyse

# ==================== 7. PIPELINE COMPLÈTE ====================

def pipeline_cnn_complet(fichier_csv='dataset_news_complet.csv'):
    """
    Pipeline complet d'entraînement et d'évaluation du CNN
    """
    print("="*70)
    print("🤖 PIPELINE CNN POUR LA CLASSIFICATION DES MALADIES ANIMALES")
    print("="*70)
    
    # 1. Chargement des données
    df = charger_et_preparer_donnees(fichier_csv)
    
    # 2. Préparation des textes
    textes, labels, df = preparer_textes_et_labels(df)
    
    # 3. Préparation pour CNN
    X, y, tokenizer, label_encoder, num_classes = preparer_donnees_cnn(
        textes, labels, max_words=5000, max_len=150
    )
    
    # 4. Split train/test/validation
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"\n📊 Split des données:")
    print(f"  Train: {X_train.shape[0]} échantillons")
    print(f"  Validation: {X_val.shape[0]} échantillons")
    print(f"  Test: {X_test.shape[0]} échantillons")
    
    # 5. Création du modèle
    model = creer_modele_cnn_simple(
    vocab_size=len(tokenizer.word_index),
    max_len=150,
    num_classes=num_classes
    )
    
    # 6. Entraînement
    history = entrainer_modele(
        model, X_train, y_train, X_val, y_val,
        epochs=30, batch_size=32
    )
    
    # 7. Visualisation de l'entraînement
    visualiser_entrainement(history)
    
    # 8. Évaluation
    y_pred, accuracy = evaluer_modele(model, X_test, y_test, label_encoder)
    
    # 9. Analyse détaillée
    df_analyse = analyser_resultats(model, X_test, y_test, label_encoder, tokenizer, 150)
    
    # 10. Démo de prédiction
    demo_prediction(model, tokenizer, label_encoder, 150)
    
    # Sauvegarder le tokenizer et label encoder pour réutilisation
    import pickle
    
    with open('tokenizer_cnn.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    
    with open('label_encoder_cnn.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("\n" + "="*70)
    print("✅ PIPELINE TERMINÉE AVEC SUCCÈS!")
    print("="*70)
    print(f"📁 Fichiers générés:")
    print(f"  - meilleur_modele_cnn.h5 (modèle)")
    print(f"  - tokenizer_cnn.pkl (tokenizer)")
    print(f"  - label_encoder_cnn.pkl (encodeur de labels)")
    print(f"  - performance_cnn_par_classe.csv (métriques)")
    print(f"  - matrice_confusion_cnn.png (visualisation)")
    print(f"  - courbes_entrainement_cnn.png (visualisation)")
    
    return model, tokenizer, label_encoder, df_analyse

# ==================== 8. FONCTION DE PRÉDICTION UTILISABLE ====================

def charger_modele_et_predire():
    """
    Charge le modèle entraîné et permet de faire des prédictions
    """
    try:
        # Charger le modèle
        model = tf.keras.models.load_model('meilleur_modele_cnn.h5')
        
        # Charger le tokenizer et label encoder
        import pickle
        with open('tokenizer_cnn.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        
        with open('label_encoder_cnn.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        print("✅ Modèle chargé avec succès!")
        
        # Interface de prédiction
        while True:
            print("\n" + "-"*50)
            texte = input("Entrez un texte à analyser (ou 'quit' pour quitter): ")
            
            if texte.lower() == 'quit':
                break
            
            if len(texte.strip()) < 10:
                print("⚠️ Texte trop court. Essayez avec plus de contenu.")
                continue
            
            # Prédiction
            prediction, top_3_labels, top_3_probas = predire_maladie(
                model, texte, tokenizer, label_encoder, 150
            )
            
            print(f"\n🔮 Résultats de l'analyse:")
            print(f"Maladie probable: {prediction} ({top_3_probas[0]:.2%} de confiance)")
            print(f"\nTop 3 prédictions:")
            for i, (label, proba) in enumerate(zip(top_3_labels, top_3_probas), 1):
                print(f"{i}. {label}: {proba:.2%}")
            
            # Suggestions basées sur la prédiction
            print(f"\n💡 Suggestions:")
            if "grippe aviaire" in prediction.lower():
                print("  • Surveiller les oiseaux migrateurs")
                print("  • Renforcer la biosécurité")
            elif "rage" in prediction.lower():
                print("  • Vérifier la vaccination")
                print("  • Signaler aux autorités vétérinaires")
    
    except Exception as e:
        print(f"❌ Erreur: {e}")
        print("Veuillez d'abord exécuter le pipeline d'entraînement.")

# ==================== MAIN ====================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'predire':
        # Mode prédiction
        charger_modele_et_predire()
    else:
        # Mode entraînement complet
        pipeline_cnn_complet()