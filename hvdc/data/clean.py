"""Rimuove dal corpus i report vuoti (word_count == 0)."""

import os
import json
import pandas as pd

from hvdc.paths import (
    GOLD_INTERIM, SILVER_INTERIM, GOLD_CSV, SILVER_CSV, EMPTY_DREAMS_LOG,
)


def clean_dataset(directory, is_gold, removed_list, csv_file):
    json_files = sorted(directory.glob("*.json"))
    removed_count = 0
    
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        original_len = len(data["dreams"])
        # Keep only dreams with word_count > 0
        valid_dreams = []
        for d in data["dreams"]:
            if d.get("word_count", 0) > 0:
                valid_dreams.append(d)
            else:
                removed_list.append(f"{'GOLD' if is_gold else 'SILVER'} | {d.get('dream_id')}")
                removed_count += 1
                
        if len(valid_dreams) != original_len:
            data["dreams"] = valid_dreams
            with open(jf, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
    # Clean CSV
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        original_len = len(df)
        df_clean = df[df["word_count"] > 0]
        if len(df_clean) != original_len:
            df_clean.to_csv(csv_file, index=False)
            
    return removed_count

def main():
    removed_list = []
    
    print("Pulizia Gold Dataset...")
    gold_removed = clean_dataset(GOLD_INTERIM, True, removed_list, GOLD_CSV)
    print(f"Rimossi {gold_removed} sogni dal Gold Dataset.")

    print("Pulizia Silver Dataset...")
    silver_removed = clean_dataset(SILVER_INTERIM, False, removed_list, SILVER_CSV)
    print(f"Rimossi {silver_removed} sogni dal Silver Dataset.")

    with open(EMPTY_DREAMS_LOG, "w", encoding="utf-8") as f:
        f.write("Elenco dei sogni rimossi a causa del word_count == 0\n")
        f.write("="*60 + "\n")
        for line in removed_list:
            f.write(line + "\n")
            
    print(f"Elenco dei sogni rimossi salvato in {EMPTY_DREAMS_LOG}")

if __name__ == "__main__":
    main()
