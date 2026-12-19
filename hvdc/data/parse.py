"""Parsing degli XML DreamBank verso il formato canonico json + csv."""

import os
import re
import json
import csv
from collections import defaultdict

# Assicuriamoci che BeautifulSoup sia installato per fare un parsing tollerante agli errori
try:
    from bs4 import BeautifulSoup
except ImportError:
    print("BeautifulSoup non trovato. Esegui: pip install beautifulsoup4 lxml")
    import sys
    sys.exit(1)

from hvdc.config import CATEGORIES
from hvdc.paths import (
    GOLD_XML, SILVER_XML, GOLD_INTERIM, SILVER_INTERIM,
    GOLD_CSV, SILVER_CSV, ensure_dirs,
)

def clean_text(text):
    if not text:
        return ""
    # Rimuovi newlines e spazi extra multipli
    return " ".join(text.strip().split())

def normalize_code(code_str):
    if not code_str:
        return ""
    # Rimuovi gli spazi
    code_str = code_str.replace(" ", "").upper()
    return code_str

def parse_xml_file(filepath, is_gold):
    print(f"Parsing {filepath}...")
    
    # Leggiamo il file ignorando errori di decodifica (tolleranza)
    with open(filepath, "r", encoding="windows-1252", errors="replace") as f:
        content = f.read()
    
    # BeautifulSoup con html.parser è molto tollerante verso XML malformati
    soup = BeautifulSoup(content, 'html.parser')
    
    collections_data = []
    all_dreams = []
    
    collections = soup.find_all("collection")
    for col in collections:
        col_id_tag = col.find("id")
        if not col_id_tag:
            continue
        col_id = col_id_tag.get_text(strip=True)
        col_name = col.find("name").get_text(strip=True) if col.find("name") else ""
        col_type = col.find("type").get_text(strip=True) if col.find("type") else ""
        col_sex = col.find("sex").get_text(strip=True) if col.find("sex") else ""
        col_age = col.find("age").get_text(strip=True) if col.find("age") else ""
        col_time = col.find("time").get_text(strip=True) if col.find("time") else ""
        
        # Determina se è a 9 categorie o 13 (per il gold corpus)
        is_9_category_only = (col_id not in ["norms-f", "norms-m"]) if is_gold else False
        is_uncoded = not is_gold
        
        col_dreams = []
        
        dreams = col.find_all("dream", recursive=False)
        for dream in dreams:
            d_num = dream.find("number").get_text(strip=True) if dream.find("number") else ""
            d_date = dream.find("date").get_text(strip=True) if dream.find("date") else ""
            d_report = dream.find("report").get_text(strip=True) if dream.find("report") else ""
            
            dream_id = f"{col_id}_{d_num}"
            cleaned_report = clean_text(d_report)
            word_count = len(cleaned_report.split())
            
            codes_dict = {cat: [] for cat in CATEGORIES}
            
            if is_gold:
                codings = dream.find("codings")
                if codings:
                    for cat in CATEGORIES:
                        cat_tags = codings.find_all(cat, recursive=False)
                        for cat_tag in cat_tags:
                            # Se la categoria è semplice es. <char>1MKA</char>
                            # Altrimenti ha dei sotto-tag es. <fri><code>1&gt;</code><init>D</init>...
                            if cat_tag.find():
                                # Ha figli
                                code_parts = []
                                # Estraiamo i testi dai figli nell'ordine e uniamoli con '|' per averli flat
                                for child in cat_tag.find_all(recursive=False):
                                    code_parts.append(normalize_code(child.get_text(strip=True)))
                                codes_dict[cat].append("|".join(code_parts))
                            else:
                                # Non ha figli, testo diretto
                                codes_dict[cat].append(normalize_code(cat_tag.get_text(strip=True)))
            
            all_codes_flat = []
            n_categories_coded = 0
            
            for cat in CATEGORIES:
                if codes_dict[cat]:
                    n_categories_coded += 1
                    all_codes_flat.extend(codes_dict[cat])
            
            n_codes = len(all_codes_flat)
            
            dream_obj = {
                "dream_id": dream_id,
                "date": d_date,
                "text": cleaned_report,
                "word_count": word_count,
                "is_9_category_only": is_9_category_only,
                "is_uncoded": is_uncoded,
                "n_codes": n_codes,
                "n_categories_coded": n_categories_coded,
                "all_codes": all_codes_flat,
                "codes": codes_dict
            }
            
            col_dreams.append(dream_obj)
            
            # Per il CSV, aggiungiamo il nome della collezione
            csv_row = dream_obj.copy()
            csv_row["collection_name"] = col_name
            # Mettiamo i codes nel csv come JSON string
            for cat in CATEGORIES:
                csv_row[cat] = json.dumps(codes_dict[cat])
            csv_row["all_codes"] = json.dumps(all_codes_flat)
            del csv_row["codes"] # eliminiamo l'oggetto dict per appiattire
            
            all_dreams.append(csv_row)
        
        # Salviamo il JSON per questa collezione
        collection_json = {
            "collection_id": col_id,
            "name": col_name,
            "sex": col_sex,
            "age": col_age,
            "time": col_time,
            "type": col_type,
            "dreams": col_dreams
        }
        
        # gold e silver vivono in directory separate: il nome del file e' il
        # collection_id nudo, senza prefissi (nessun rischio di collisione).
        target_dir = GOLD_INTERIM if is_gold else SILVER_INTERIM
        json_path = target_dir / f"{col_id}.json"
        with open(json_path, "w", encoding="utf-8") as outf:
            json.dump(collection_json, outf, indent=2, ensure_ascii=False)
            
    return all_dreams

def main():
    print("Iniziando il parsing dei dataset...")
    ensure_dirs()
    gold_dreams = parse_xml_file(GOLD_XML, is_gold=True)
    silver_dreams = parse_xml_file(SILVER_XML, is_gold=False)

    # Export CSVs
    csv_columns = [
        "dream_id", "collection_name", "date", "text", "word_count", 
        "is_9_category_only", "is_uncoded", "n_codes", "n_categories_coded", "all_codes"
    ] + CATEGORIES
    
    print("Scrivendo gold_corpus.csv...")
    with open(GOLD_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for d in gold_dreams:
            writer.writerow(d)
            
    print("Scrivendo silver_corpus.csv...")
    with open(SILVER_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for d in silver_dreams:
            writer.writerow(d)
            
    print(f"Completato! Salvati {len(gold_dreams)} record in gold_corpus.csv e {len(silver_dreams)} in silver_corpus.csv.")
    
if __name__ == "__main__":
    main()
