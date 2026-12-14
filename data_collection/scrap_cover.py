"""
Récupération d'une pochette depuis Metal Archives via Firefox (Selenium).

Ce module ne télécharge rien sur le disque : `get_metal_archives_cover`
retourne un triplet ``(nom de fichier, type MIME, contenu binaire)`` ou
``None`` ; c'est ``enrich_covers.py`` qui écrit le fichier et met à jour le
JSON. Le contenu passe par une session navigateur réelle (Firefox headless,
User-Agent Firefox) parce que Metal Archives est protégé par Cloudflare :
la visite de la page d'accueil établit les cookies de session, réutilisés
ensuite pour télécharger l'image avec leur ``Referer``.

Lancement : ce fichier n'a pas de point d'entrée propre, il est importé par
``data_collection/enrich_covers.py`` (lancer ce dernier depuis
``data_collection/``, car l'import y est relatif au dossier courant).
"""

import os
import urllib.parse
import requests
from pathlib import Path

try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.common.exceptions import TimeoutException, NoSuchElementException
    from selenium.webdriver.firefox.options import Options
    from selenium.webdriver.firefox.service import Service
    try:
        from webdriver_manager.firefox import GeckoDriverManager
        GECKO_MANAGER_AVAILABLE = True
    except ImportError:
        GECKO_MANAGER_AVAILABLE = False
except ImportError:
    print("Erreur : Paquets Selenium Firefox manquants. Installez-les avec : pip install selenium webdriver-manager")
    raise

BASE_ALBUM_URL = "https://www.metal-archives.com/albums/"

def init_selenium_driver(headless=True):
    """
    Initialise Firefox pour contourner Cloudflare de la même manière. (pareil que matallum_webscrapper mais avec firefox et pas chrome)

    Le driver Gecko est récupéré via ``webdriver-manager`` s'il est installé,
    sinon Selenium utilise le ``geckodriver`` déjà présent dans le PATH.
    La visite de la page d'accueil établit la session Cloudflare nécessaire
    aux pages d'albums et au téléchargement des images.
    """
    firefox_options = Options()
    if headless:
        firefox_options.add_argument("--headless")
        
    # User-Agent réaliste pour Firefox
    firefox_options.set_preference("general.useragent.override", "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0")
    
    driver = None
    try:
        if GECKO_MANAGER_AVAILABLE:
            driver_path = GeckoDriverManager().install()
            service = Service(driver_path)
            driver = webdriver.Firefox(service=service, options=firefox_options)
        else:
            driver = webdriver.Firefox(options=firefox_options)
        
        # Délais généreux : le site et le challenge Cloudflare sont lents.
        driver.set_page_load_timeout(30)
        driver.implicitly_wait(5)

        # Visite initiale de la page d'accueil pour établir la session Cloudflare
        driver.get('https://www.metal-archives.com/')
        return driver
        
    except Exception as e:
        print(f"Erreur d'initialisation du driver Firefox : {e}")
        if driver:
            try:
                driver.quit()
            except:
                pass
        raise e

def format_album_url(artist_name: str, album_name: str) -> str:
    """
    Formate le nom de l'album et du band pour remplacer les espace par des _ pour simplifier la recherche de la page
    """
    f_artist = artist_name.strip().replace(' ', '_')
    f_album = album_name.strip().replace(' ', '_')
    encoded_artist = urllib.parse.quote(f_artist, safe='_')
    encoded_album = urllib.parse.quote(f_album, safe='_')
    return f"{BASE_ALBUM_URL}{encoded_artist}/{encoded_album}/"

def get_metal_archives_cover(driver, artist_name, album_name):
    """
    Visite la page de l'album via Firefox, récupère l'URL de la cover via id="cover",
    et télécharge l'image en binaire.
    """
    url = format_album_url(artist_name, album_name)
    
    try:
        driver.get(url)
        
        wait = WebDriverWait(driver, 5)
        cover_element = wait.until(EC.presence_of_element_located((By.ID, "cover")))
        
        cover_url = cover_element.get_attribute("href")
        if not cover_url:
            return None
            
        # Le téléchargement direct de l'image exige les cookies de la session
        # navigateur et le Referer de la page d'album, sinon le serveur refuse.
        selenium_cookies = {cookie['name']: cookie['value'] for cookie in driver.get_cookies()}
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
            "Referer": url
        }
        
        img_res = requests.get(cover_url, cookies=selenium_cookies, headers=headers, timeout=10)
        if img_res.status_code == 200:
            filename = cover_url.split("/")[-1].split("?")[0]
            mime_type = img_res.headers.get("Content-Type", "image/jpeg")
            return filename, mime_type, img_res.content
            
    except (TimeoutException, NoSuchElementException):
        print(f"Cover introuvable pour '{album_name}'")
    except Exception as e:
        print(f"Erreur lors du scraping de la cover : {e}")
        
    return None