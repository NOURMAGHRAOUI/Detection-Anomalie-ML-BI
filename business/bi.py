# ---------------------------- IMPORTS ----------------------------
import os
import re
import csv
import json
import requests
from langdetect import detect, DetectorFactory, LangDetectException
from bs4 import BeautifulSoup
from datetime import datetime
import nltk
import tldextract
from dateutil import parser as dateparser
import PyPDF2
import logging
import time
import spacy
from collections import defaultdict
import heapq
import unicodedata

# --------------------------- CONFIG ------------------------------
DetectorFactory.seed = 0

# Configurer le logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Chemins
PDF_URLS = "groupe17 - groupe17.pdf"
OUTPUT_CSV = "dataset_news_complet.csv"

# ----------------- FONCTIONS MANQUANTES AJOUTÉES -----------------

def est_url_valide(url):
    """Vérifie si l'URL semble valide et accessible"""
    if not url or len(url) < 10:
        return False
    
    if not re.match(r'^https?://', url):
        return False
    
    extensions = ['.pdf', '.jpg', '.jpeg', '.png', '.gif', '.mp4', '.mp3', '.zip', '.rar']
    if any(url.lower().endswith(ext) for ext in extensions):
        return False
    
    return True

def lire_urls_du_pdf(pdf_path):
    """Lecture des URLs depuis le PDF"""
    urls = []
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    # Chercher URLs
                    url_patterns = [
                        r'https?://[^\s<>"\']+',
                        r'www\.[^\s<>"\']+\.[a-z]{2,}',
                    ]
                    
                    for pattern in url_patterns:
                        matches = re.findall(pattern, text)
                        urls.extend(matches)
        
        # Nettoyer et dédupliquer
        urls_nettoyees = []
        for url in set(urls):
            url = url.strip(' .,;:()[]{}"\'')
            if url.endswith('.'):
                url = url[:-1]
            
            if est_url_valide(url):
                urls_nettoyees.append(url)
        
        print(f"✅ {len(urls_nettoyees)} URLs valides trouvées dans le PDF")
        return urls_nettoyees[:50]  # Limiter à 50 pour le projet
        
    except Exception as e:
        print(f"❌ Erreur lecture PDF: {e}")
        return []

def extraire_date_ameliorée(soup, texte, url):
    """Extraction améliorée de la date"""
    dates_trouvees = []
    
    # 1. Métadonnées HTML
    meta_patterns = [
        {"property": "article:published_time"},
        {"property": "og:published_time"},
        {"name": "pubdate"},
        {"name": "date"},
        {"name": "publish-date"},
        {"itemprop": "datePublished"},
        {"property": "publish_date"},
    ]
    
    for pattern in meta_patterns:
        meta = soup.find("meta", pattern)
        if meta and meta.get("content"):
            dates_trouvees.append(meta["content"])
    
    # 2. Balises HTML structurées
    date_selectors = ["time", ".date", ".published", ".timestamp", 
                     ".article-date", ".post-date", ".news-date", ".dateline"]
    
    for selector in date_selectors:
        elements = soup.select(selector)
        for element in elements:
            if element.get("datetime"):
                dates_trouvees.append(element["datetime"])
            elif element.get_text().strip():
                dates_trouvees.append(element.get_text().strip())
    
    # 3. Regex dans le texte
    patterns = [
        # Format français
        r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',
        r'\b(\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4})\b',
        r'\b(?:le\s+)?(\d{1,2}\s+\w+\s+\d{4})\b',
        # Format anglais
        r'\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b',
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
        # Format arabe (année Hijri parfois mentionnée)
        r'\b(\d{4}-\d{2}-\d{2})\b',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, texte[:2000], re.IGNORECASE)
        dates_trouvees.extend(matches)
    
    # 4. Date dans l'URL (souvent présent dans les blogs)
    url_date_patterns = [
        r'/(\d{4})/(\d{1,2})/(\d{1,2})/',
        r'/(\d{4})-(\d{1,2})-(\d{1,2})/',
        r'_(\d{4})(\d{2})(\d{2})',
    ]
    
    for pattern in url_date_patterns:
        match = re.search(pattern, url)
        if match:
            if len(match.groups()) == 3:
                year, month, day = match.groups()
                dates_trouvees.append(f"{day}-{month}-{year}")
    
    # 5. Parser la première date valide
    for date_str in dates_trouvees[:5]:  # Essayer les 5 premières
        try:
            dt = dateparser.parse(date_str, fuzzy=True, dayfirst=True)
            if dt:
                return dt.strftime("%d-%m-%Y")
        except:
            continue
    
    return datetime.now().strftime("%d-%m-%Y")

# ----------------- LISTE AMÉLIORÉE DES MALADIES ANIMALES -----------------
MALADIES_ANIMALES = {
    # Grippe aviaire
    "grippe aviaire": ["grippe aviaire", "influenza aviaire", "avian influenza", "bird flu", 
                      "H5N1", "H5N8", "H7N9", "H5", "H7", "H9N2", "H5N5"],
    
    # Maladies équines
    "grippe équine": ["grippe équine", "equine influenza"],
    "anémie infectieuse équine": ["anémie infectieuse équine", "equine infectious anemia", "eia"],
    "myéloencéphalite à protozoaire": ["myéloencéphalite à protozoaire", "equine protozoal myeloencephalitis", "epm"],
    "rhinopneumonie": ["rhinopneumonie", "equine herpesvirus", "ehv", "ehv-1", "ehv-2", "ehv-3", "ehv-4", "ehv-5"],
    "rage équine": ["rage du cheval", "equine rabies"],
    "morve": ["morve", "glanders"],
    "dourine": ["dourine"],
    "artérite virale équine": ["artérite virale équine", "equine viral arteritis", "eva"],
    "adénite équine": ["adénite équine", "equine adenitis", "strangles", "streptococcus equi"],
    
    # Maladies bovines
    "fièvre aphteuse": ["fièvre aphteuse", "foot and mouth disease", "fmd"],
    "brucellose": ["brucellose", "brucellosis"],
    "tuberculose bovine": ["tuberculose bovine", "bovine tuberculosis"],
    "leucose bovine": ["leucose bovine", "bovine leukemia", "blv"],
    "fièvre catarrhale": ["fièvre catarrhale", "bluetongue"],
    "diarrhée virale bovine": ["diarrhée virale bovine", "bvd", "bovine viral diarrhea"],
    "rage bovine": ["rage bovine"],
    
    # Maladies porcines
    "peste porcine africaine": ["peste porcine africaine", "african swine fever", "asf"],
    "peste porcine classique": ["peste porcine classique", "classical swine fever", "hog cholera"],
    "syndrome dysgénésique et respiratoire": ["syndrome dysgénésique et respiratoire", "porcine reproductive and respiratory syndrome", "prrs"],
    "grippe porcine": ["grippe porcine", "swine influenza", "h1n1"],
    
    # Maladies ovines/caprines
    "clavelée": ["clavelée", "sheeppox", "goatpox"],
    "fièvre charbonneuse": ["fièvre charbonneuse", "anthrax"],
    "fièvre Q": ["fièvre Q", "q fever"],
    "paratuberculose": ["paratuberculose", "johne's disease"],
    "rage ovine": ["rage ovine", "sheep rabies"],
    
    # Maladies aviaires
    "maladie de newcastle": ["maladie de newcastle", "newcastle disease"],
    "choléra aviaire": ["choléra aviaire", "fowl cholera"],
    "bronchite infectieuse": ["bronchite infectieuse", "infectious bronchitis"],
    "coryza infectieux": ["coryza infectieux", "infectious coryza"],
    "variole aviaire": ["variole aviaire", "fowlpox"],
    "syndrome de chute de ponte": ["syndrome de chute de ponte", "egg drop syndrome"],
    
    # Maladies canines
    "maladie de carré": ["maladie de carré", "canine distemper"],
    "parvovirose canine": ["parvovirose canine", "canine parvovirus"],
    "hépatite de rubarth": ["hépatite de rubarth", "canine adenovirus"],
    "rage canine": ["rage canine", "canine rabies"],
    "leptospirose": ["leptospirose", "leptospirosis"],
    "toux du chenil": ["toux du chenil", "kennel cough"],
    
    # Maladies félines
    "leucose féline": ["leucose féline", "feline leukemia", "felv"],
    "péritonite infectieuse féline": ["péritonite infectieuse féline", "feline infectious peritonitis", "fip"],
    "panleucopénie féline": ["panleucopénie féline", "feline panleukopenia"],
    "rage féline": ["rage féline", "feline rabies"],
    "calicivirose féline": ["calicivirose féline", "feline calicivirus"],
    "rhinotrachéite virale féline": ["rhinotrachéite virale féline", "feline herpesvirus"],
    
    # Maladies des animaux sauvages
    "peste bovine": ["peste bovine", "rinderpest"],
    "rage sauvage": ["rage sauvage", "wildlife rabies"],
    "maladie hémorragique épizootique": ["maladie hémorragique épizootique", "epizootic hemorrhagic disease"],
    "variole du singe": ["variole du singe", "monkeypox"],
    "virus du nil occidental": ["virus du nil occidental", "west nile virus", "west nile fever"],
    "encéphalite équine de l'est": ["encéphalite équine de l'est", "eastern equine encephalitis", "eee"],
    
    # Zoonoses importantes
    "rage": ["rage", "rabies"],
    "grippe aviaire H5N1": ["grippe aviaire H5N1", "avian influenza H5N1"],
    "grippe aviaire H7N9": ["grippe aviaire H7N9", "avian influenza H7N9"],
    "coronavirus": ["coronavirus", "covid-19 animal", "sars-cov-2 animal"],
    "salmonellose": ["salmonellose", "salmonella"],
    "fièvre de la vallée du rift": ["fièvre de la vallée du rift", "rift valley fever"],
    "fièvre hémorragique de crimée-congo": ["fièvre hémorragique de crimée-congo", "crimean-congo hemorrhagic fever"],
}

# DICTIONNAIRE COMPLET DES PAYS ET VILLES
LIEUX_GEOGRAPHIQUES = {
    # Pays
    "france": ["france", "français", "french", "frances", "francesa"],
    "états-unis": ["états-unis", "usa", "united states", "estados unidos", "america"],
    "canada": ["canada", "canadien", "canadian"],
    "royaume-uni": ["royaume-uni", "uk", "united kingdom", "angleterre", "england"],
    "allemagne": ["allemagne", "germany", "deutschland", "alemania"],
    "espagne": ["espagne", "spain", "españa", "espanha"],
    "italie": ["italie", "italy", "italia"],
    "australie": ["australie", "australia"],
    "japon": ["japon", "japan", "japón"],
    "chine": ["chine", "china", "chinoise"],
    "inde": ["inde", "india"],
    "brésil": ["brésil", "brazil", "brasil"],
    "mexique": ["mexique", "mexico"],
    "argentine": ["argentine", "argentina"],
    "afrique du sud": ["afrique du sud", "south africa"],
    
    # Régions françaises
    "normandie": ["normandie", "normandy"],
    "bretagne": ["bretagne", "brittany"],
    "provence-alpes-côte d'azur": ["provence-alpes-côte d'azur", "paca"],
    "auvergne-rhône-alpes": ["auvergne-rhône-alpes", "auvergne", "rhône-alpes"],
    "occitanie": ["occitanie", "occitania"],
    "nouvelle-aquitaine": ["nouvelle-aquitaine", "aquitaine"],
    "hauts-de-france": ["hauts-de-france"],
    "grand est": ["grand est", "alsace", "lorraine", "champagne"],
    "corse": ["corse", "corsica"],
    
    # Villes françaises
    "paris": ["paris"],
    "lyon": ["lyon", "lyonnais"],
    "marseille": ["marseille"],
    "toulouse": ["toulouse"],
    "nice": ["nice"],
    "nantes": ["nantes"],
    "strasbourg": ["strasbourg"],
    "montpellier": ["montpellier"],
    "bordeaux": ["bordeaux"],
    "lille": ["lille"],
    
    # Villes internationales
    "new york": ["new york", "nyc"],
    "londres": ["londres", "london"],
    "tokyo": ["tokyo", "tōkyō"],
    "berlin": ["berlin"],
    "madrid": ["madrid"],
    "rome": ["rome", "roma"],
    "moscou": ["moscou", "moscow"],
    "pekin": ["pekin", "beijing"],
    "dubaï": ["dubaï", "dubai"],
    
    # États américains
    "californie": ["californie", "california", "cal"],
    "texas": ["texas", "tx"],
    "floride": ["floride", "florida", "fl"],
    "new york": ["new york", "ny"],
    "ohio": ["ohio", "oh"],
    "michigan": ["michigan", "mi"],
    "illinois": ["illinois", "il"],
    "colorado": ["colorado", "co"],
    "arizona": ["arizona", "az"],
    "virginie": ["virginie", "virginia", "va"],
    
    # Provinces canadiennes
    "ontario": ["ontario", "on"],
    "quebec": ["quebec", "québec", "qc"],
    "colombie-britannique": ["colombie-britannique", "british columbia", "bc"],
    "alberta": ["alberta", "ab"],
    
    # Pays arabes/francophones
    "maroc": ["maroc", "morocco", "المغرب"],
    "algérie": ["algérie", "algeria", "الجزائر"],
    "tunisie": ["tunisie", "tunisia", "تونس"],
    "sénégal": ["sénégal", "senegal", "السنغال"],
    "côte d'ivoire": ["côte d'ivoire", "ivory coast", "ساحل العاج"],
    "égypte": ["égypte", "egypt", "مصر"],
    "arabie saoudite": ["arabie saoudite", "saudi arabia", "السعودية"],
    "qatar": ["qatar", "قطر"],
    "émetats arabes unis": ["émetats arabes unis", "uae", "الإمارات"],
    
    # Autres régions
    "amérique latine": ["amérique latine", "latin america"],
    "europe": ["europe", "european"],
    "asie": ["asie", "asia", "asian"],
    "afrique": ["afrique", "africa", "african"],
    "océanie": ["océanie", "oceania"],
    "moyen-orient": ["moyen-orient", "middle east"],
}

def normaliser_texte(texte):
    """Normalise le texte pour une meilleure détection"""
    if not texte:
        return ""
    
    # Convertir en minuscules
    texte = texte.lower()
    
    # Normaliser les caractères Unicode
    texte = unicodedata.normalize('NFKD', texte).encode('ascii', 'ignore').decode('ascii')
    
    # Remplacer les caractères spéciaux
    texte = re.sub(r'[^\w\s\-\.]', ' ', texte)
    
    # Supprimer les espaces multiples
    texte = re.sub(r'\s+', ' ', texte)
    
    return texte.strip()

def detecter_maladies_ameliore(texte):
    """Détection améliorée des maladies animales avec contexte"""
    if not texte:
        return "Non spécifiée", "Aucun animal détecté", False
    
    texte_norm = normaliser_texte(texte)
    mots = texte_norm.split()
    
    # 1. Détection avec scoring contextuel
    maladies_scores = {}
    details_maladies = {}
    
    for maladie_norm, variantes in MALADIES_ANIMALES.items():
        score_total = 0
        occurrences = []
        
        for variante in variantes:
            variante_norm = normaliser_texte(variante)
            
            # Recherche exacte avec word boundaries
            pattern = r'\b' + re.escape(variante_norm) + r'\b'
            matches = re.finditer(pattern, texte_norm)
            
            for match in matches:
                position = match.start()
                score = 10  # Score de base
                
                # Bonus selon la position dans le texte
                if position < 500:
                    score += 5  # Dans le titre ou l'introduction
                elif position < 1000:
                    score += 2  # Dans le premier tiers
                
                # Bonus pour le contexte (mots-clés importants)
                contexte_start = max(0, position - 100)
                contexte_end = min(len(texte_norm), position + 100)
                contexte = texte_norm[contexte_start:contexte_end]
                
                mots_cles_contexte = [
                    "épidémie", "outbreak", "cas", "cases", "confirmé", "confirmed",
                    "détecté", "detected", "positif", "positive", "infection",
                    "mort", "death", "décès", "fatal", "grave", "serious",
                    "urgence", "emergency", "alerte", "alert", "propagation", "spread"
                ]
                
                for mot_cle in mots_cles_contexte:
                    if mot_cle in contexte:
                        score += 3
                
                # Bonus si la maladie est mentionnée avec des chiffres
                if re.search(r'\d+', contexte):
                    score += 2
                
                score_total += score
                occurrences.append({
                    "variante": variante,
                    "position": position,
                    "score": score,
                    "contexte": contexte
                })
        
        if score_total > 0:
            maladies_scores[maladie_norm] = score_total
            details_maladies[maladie_norm] = {
                "score_total": score_total,
                "occurrences": occurrences,
                "premiere_position": min([occ["position"] for occ in occurrences]) if occurrences else 0
            }
    
    # 2. Détection intelligente des animaux
    animaux_keywords = {
        "cheval": ["cheval", "jument", "poulain", "étalon", "équidé", "horse", "mare", "foal", "stallion"],
        "vache": ["vache", "bovin", "taureau", "veau", "bovine", "cow", "bull", "calf"],
        "porc": ["porc", "cochon", "truie", "verrat", "porcelet", "pig", "swine", "sow", "boar", "piglet"],
        "mouton": ["mouton", "brebis", "agneau", "bélier", "ovin", "sheep", "ewe", "lamb", "ram"],
        "chèvre": ["chèvre", "bouc", "chevreau", "caprin", "goat", "buck", "kid"],
        "poulet": ["poulet", "poule", "coq", "poussin", "volaille", "chicken", "hen", "rooster", "chick", "poultry"],
        "canard": ["canard", "duck"],
        "dinde": ["dinde", "turkey"],
        "chien": ["chien", "chiot", "canin", "dog", "puppy", "canine"],
        "chat": ["chat", "chaton", "félin", "cat", "kitten", "feline"],
        "oiseau": ["oiseau", "avian", "bird"],
        "lapin": ["lapin", "rabbit"],
        "dauphin": ["dauphin", "dolphin"],
        "phoque": ["phoque", "seal"],
        "morse": ["morse", "walrus"],
    }
    
    animaux_detectes = set()
    
    for animal, keywords in animaux_keywords.items():
        for keyword in keywords:
            if re.search(r'\b' + re.escape(keyword) + r'\b', texte_norm):
                animaux_detectes.add(animal.capitalize())
                break
    
    # 3. Déterminer la maladie principale
    if maladies_scores:
        # Trier par score
        maladies_triees = sorted(maladies_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Appliquer des critères supplémentaires
        for maladie, score in maladies_triees:
            # Bonus si maladie mentionnée tôt dans le texte
            if details_maladies[maladie]["premiere_position"] < 300:
                maladies_scores[maladie] += 15
            
            # Bonus si maladie associée à des animaux détectés
            for animal in animaux_detectes:
                animal_lower = animal.lower()
                # Vérifier si l'animal est mentionné près de la maladie
                for occ in details_maladies[maladie]["occurrences"]:
                    if animal_lower in occ["contexte"]:
                        maladies_scores[maladie] += 5
                        break
        
        # Re-trier
        maladies_triees = sorted(maladies_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Choisir la maladie principale
        maladie_principale = maladies_triees[0][0]
        
        # Formater les animaux
        animaux_str = ", ".join(sorted(animaux_detectes)[:5]) if animaux_detectes else "Non spécifié"
        
        return maladie_principale, animaux_str, True
    
    else:
        # Aucune maladie détectée spécifiquement
        animaux_str = ", ".join(sorted(animaux_detectes)[:3]) if animaux_detectes else "Non spécifié"
        
        # Vérifier le contexte vétérinaire
        termes_veto = ["vétérinaire", "veterinary", "santé animale", "animal health", 
                      "maladie animale", "animal disease", "épidémie", "outbreak"]
        
        contexte_veto = any(re.search(r'\b' + re.escape(terme) + r'\b', texte_norm) for terme in termes_veto)
        
        if animaux_detectes or contexte_veto:
            return "Maladie animale non spécifiée", animaux_str, contexte_veto
        else:
            return "Non spécifiée", "Aucun animal détecté", False

def extraire_lieu_ameliore(texte, soup, url):
    """Extraction améliorée des lieux avec détection géographique précise"""
    
    # 1. D'abord chercher dans les métadonnées
    lieux_trouves = []
    
    meta_patterns = [
        {"property": "article:location"},
        {"property": "og:locality"},
        {"name": "location"},
        {"property": "place:location"},
        {"itemprop": "location"},
    ]
    
    for pattern in meta_patterns:
        meta = soup.find("meta", pattern)
        if meta and meta.get("content"):
            lieux_trouves.append(meta["content"])
    
    # 2. Analyser le texte avec dictionnaire géographique
    texte_norm = normaliser_texte(texte[:5000])  # Limiter pour la performance
    
    for lieu_norm, variantes in LIEUX_GEOGRAPHIQUES.items():
        for variante in variantes:
            if re.search(r'\b' + re.escape(variante) + r'\b', texte_norm):
                lieux_trouves.append(lieu_norm.capitalize())
                break
    
    # 3. Recherche de patterns spécifiques
    patterns = [
        # Pattern: "à Paris", "en France", "dans le Texas"
        r'\b(?:à|au|aux|en|dans|sur|à\s+|in|at|from)\s+([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-]+\s*(?:(?:du|de\s+la|des|d\'|l\'|el)\s+)?[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-]*)',
        
        # Pattern pour les régions administratives
        r'\b(?:région|département|province|state|county|municipalité)\s+(?:de\s+|d\'|du\s+)?([A-ZÀ-ÖØ-Þ][\w\-]+(?:\s+[A-ZÀ-ÖØ-Þ][\w\-]+)*)',
        
        # Pattern pour les villes avec articles
        r'\b(?:ville|city|municipio|commune)\s+(?:de\s+|d\'|du\s+)?([A-ZÀ-ÖØ-Þ][\w\-]+(?:\s+[A-ZÀ-ÖØ-Þ][\w\-]+)*)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, texte[:2000], re.IGNORECASE)
        for match in matches:
            # Filtrer les faux positifs
            if len(match.split()) <= 4 and len(match) > 2:
                lieux_trouves.append(match)
    
    # 4. Analyser l'URL pour des indices géographiques
    url_lower = url.lower()
    for lieu_norm, variantes in LIEUX_GEOGRAPHIQUES.items():
        for variante in variantes:
            if variante in url_lower:
                lieux_trouves.append(lieu_norm.capitalize())
                break
    
    # 5. Nettoyer et prioriser les résultats
    lieux_filtres = []
    for lieu in lieux_trouves:
        lieu_str = str(lieu).strip()
        if lieu_str and len(lieu_str) > 2 and lieu_str.lower() not in ["http", "https", "www", "com", "org", "fr", "en"]:
            # Capitaliser correctement
            if lieu_str.isupper():
                lieu_str = lieu_str.title()
            lieux_filtres.append(lieu_str)
    
    # Supprimer les doublons en gardant l'ordre
    lieux_uniques = []
    for lieu in lieux_filtres:
        if lieu not in lieux_uniques:
            lieux_uniques.append(lieu)
    
    # Prioriser: pays > régions > villes
    def priorite_lieu(lieu):
        lieu_lower = lieu.lower()
        if lieu_lower in ["france", "états-unis", "canada", "royaume-uni", "allemagne"]:
            return 0  # Pays
        elif any(region in lieu_lower for region in ["normandie", "bretagne", "californie", "texas", "ontario", "quebec"]):
            return 1  # Régions/provinces
        else:
            return 2  # Villes
    
    lieux_uniques.sort(key=priorite_lieu)
    
    # Retourner le lieu le plus pertinent
    if lieux_uniques:
        return lieux_uniques[0]
    
    # Fallback: chercher des indices dans le domaine
    try:
        domain = tldextract.extract(url).domain.lower()
        if domain in ["lefigaro", "lemonde", "france"]:
            return "France"
        elif domain in ["bbc", "guardian"]:
            return "Royaume-Uni"
        elif domain in ["nytimes", "washingtonpost"]:
            return "États-Unis"
    except:
        pass
    
    return "Non spécifié"

def extraire_article_complet(url):
    """Extraction complète d'un article - Version simplifiée"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7',
        }
        
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser', from_encoding='utf-8')
        
        # 1. Titre
        titre = "Titre non trouvé"
        if soup.title and soup.title.string:
            titre = soup.title.string.strip()
        else:
            h1 = soup.find('h1')
            if h1:
                titre = h1.get_text().strip()
        
        # 2. Contenu textuel simplifié
        contenu_brut = soup.get_text()
        contenu = re.sub(r'\s+', ' ', contenu_brut).strip()
        
        # 3. Langue
        langue = "inconnue"
        try:
            if len(contenu) > 100:
                langue = detect(contenu[:500])
        except:
            pass
        
        # 4. Détection maladies et animaux
        maladie, animaux_detectes, contexte_veto = detecter_maladies_ameliore(contenu)
        
        # 5. Date
        date_pub = extraire_date_ameliorée(soup, contenu, url)
        
        # 6. Lieu amélioré
        lieu = extraire_lieu_ameliore(contenu, soup, url)
        
        # 7. Source
        source_domain = tldextract.extract(url).registered_domain
        source_type = "Médias"  # Par défaut
        
        if any(gov in source_domain for gov in ['.gouv.', '.gov.', '.state.', '.mil.']):
            source_type = "Site officiel"
        elif any(social in source_domain for social in ['facebook', 'twitter', 'instagram', 'youtube']):
            source_type = "Réseaux sociaux"
        
        # 8. Résumés simplifiés
        def faire_resume_simple(texte, nb_mots):
            mots = texte.split()
            if len(mots) <= nb_mots:
                return texte
            return ' '.join(mots[:nb_mots]) + '...'
        
        resume_50 = faire_resume_simple(contenu, 50)
        resume_100 = faire_resume_simple(contenu, 100)
        resume_150 = faire_resume_simple(contenu, 150)
        
        # 9. Statistiques
        nb_caracteres = len(contenu)
        nb_mots = len(contenu.split())
        
        # 10. Colonnes ESSENTIELLES seulement
        return {
            "url": url,
            "titre": titre[:300],
            "contenu_textuel": contenu[:5000],  # Limité à 5000 caractères
            "langue": langue,
            "nb_caracteres": nb_caracteres,
            "nb_mots": nb_mots,
            "date_publication": date_pub,
            "lieu": lieu[:100],
            "maladie": maladie,
            "animaux_detectes": animaux_detectes,
            "source_type": source_type,
            "source_domain": source_domain,
            "resume_50_mots": resume_50,
            "resume_100_mots": resume_100,
            "resume_150_mots": resume_150,
            "date_extraction": datetime.now().strftime("%d-%m-%Y %H:%M")
        }
        
    except Exception as e:
        print(f"  ✗ Erreur extraction: {e}")
        return None

def main():
    print("=" * 70)
    print("EXTRACTION OPTIMISÉE - MALADIES ANIMALES")
    print("=" * 70)
    
    # 1. Lire URLs depuis PDF
    print("\n[1/4] 📄 Lecture des URLs depuis le PDF...")
    urls = lire_urls_du_pdf(PDF_URLS)
    
    if not urls:
        print("❌ Aucune URL valide trouvée")
        return
    
    print(f"   ✅ {len(urls)} URLs à analyser")
    
    # 2. Analyser chaque URL
    print(f"\n[2/4] 🔍 Analyse des {len(urls)} URLs...")
    donnees = []
    
    for i, url in enumerate(urls, 1):
        print(f"\n[{i}/{len(urls)}] {url[:80]}...")
        
        info = extraire_article_complet(url)
        if info:
            donnees.append(info)
            print(f"   ✅ Extrait: {info['titre'][:60]}...")
            print(f"     🏥 Maladie: {info['maladie']}")
            print(f"     📍 Lieu: {info['lieu']}")
        else:
            print(f"   ❌ Échec extraction")
        
        time.sleep(0.5)  # Pause plus courte
    
    # 3. Sauvegarder les résultats
    print(f"\n[3/4] 💾 Sauvegarde des résultats ({len(donnees)} articles)...")
    
    if not donnees:
        print("❌ Aucune donnée à sauvegarder")
        return
    
    # Colonnes ESSENTIELLES seulement
    colonnes = [
        "url",
        "titre",
        "contenu_textuel",
        "langue",
        "nb_caracteres",
        "nb_mots",
        "date_publication",
        "lieu",
        "maladie",
        "animaux_detectes",
        "source_type",
        "source_domain",
        "resume_50_mots",
        "resume_100_mots",
        "resume_150_mots",
        "date_extraction"
    ]
    
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes)
        writer.writeheader()
        writer.writerows(donnees)
    
    print(f"   ✅ Dataset sauvegardé: {OUTPUT_CSV}")
    print(f"   📊 Colonnes: {', '.join(colonnes)}")
    
    # 4. Générer rapport simplifié
    print(f"\n[4/4] 📊 Génération du rapport...")
    
    rapport = f"""
{'='*70}
RAPPORT D'EXTRACTION - MALADIES ANIMALES (VERSION OPTIMISÉE)
{'='*70}

📊 PERFORMANCE
   URLs analysées: {len(urls)}
   Articles extraits: {len(donnees)}
   Taux de succès: {(len(donnees)/len(urls)*100):.1f}%

🌍 DISTRIBUTION GÉOGRAPHIQUE
"""
    
    # Analyse par lieu
    lieux_counts = {}
    for d in donnees:
        lieu = d['lieu']
        lieux_counts[lieu] = lieux_counts.get(lieu, 0) + 1
    
    for lieu, count in sorted(lieux_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        rapport += f"   {lieu}: {count} articles\n"
    
    rapport += f"""
🏥 MALADIES DÉTECTÉES
"""
    
    # Analyse par maladie
    maladies_counts = {}
    for d in donnees:
        maladie = d['maladie']
        if maladie not in ["Non spécifiée", "Maladie animale non spécifiée"]:
            maladies_counts[maladie] = maladies_counts.get(maladie, 0) + 1
    
    if maladies_counts:
        for maladie, count in sorted(maladies_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            rapport += f"   {maladie}: {count} articles\n"
    else:
        rapport += "   Aucune maladie spécifique détectée\n"
    
    rapport += f"""
✅ DONNÉES GÉNÉRÉES
   Fichier: {OUTPUT_CSV}
   Articles: {len(donnees)}
   Colonnes: {len(colonnes)}
   Date: {datetime.now().strftime('%d/%m/%Y %H:%M')}
{'='*70}
"""
    
    with open("rapport_extraction.txt", "w", encoding="utf-8") as f:
        f.write(rapport)
    
    print("   ✅ Rapport généré: rapport_extraction.txt")
    print("\n🎉 EXTRACTION TERMINÉE AVEC SUCCÈS!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Extraction interrompue")
    except Exception as e:
        print(f"\n❌ Erreur fatale: {e}")