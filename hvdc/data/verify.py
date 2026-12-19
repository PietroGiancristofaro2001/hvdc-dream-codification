"""Controlli di integrita' sul corpus prodotto dal parsing."""

import json

from hvdc.paths import GOLD_INTERIM, SILVER_INTERIM


def verify_dataset(directory, expected_count, is_gold):
    print(f"\n--- Verifying {'Gold' if is_gold else 'Silver'} Dataset in {directory} ---")
    json_files = sorted(directory.glob("*.json"))
    
    total_dreams = 0
    empty_reports = 0
    malformed_codes = 0
    missing_keys = 0
    
    required_keys = [
        "dream_id", "date", "text", "word_count", "is_9_category_only", 
        "is_uncoded", "n_codes", "n_categories_coded", "all_codes", "codes"
    ]
    
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
            dreams = data.get("dreams", [])
            total_dreams += len(dreams)
            
            for dream in dreams:
                # Key check
                if not all(k in dream for k in required_keys):
                    missing_keys += 1
                
                # Zero words
                if dream.get("word_count", 0) == 0:
                    empty_reports += 1
                
                # Check for bizarre characters in codes (if any)
                # Normal codes should be alphanumeric + spaces + standard symbols (> , =)
                for code in dream.get("all_codes", []):
                    # We expect mostly A-Z, 0-9, >, =, |, etc.
                    # This is a soft check for really strange characters
                    if not code.isascii():
                        malformed_codes += 1

    print(f"Total Dreams Parsed: {total_dreams} (Expected: {expected_count})")
    print(f"Dreams with word_count == 0: {empty_reports}")
    print(f"Dreams with missing keys: {missing_keys}")
    print(f"Dreams with non-ASCII (malformed) codes: {malformed_codes}")
    
    if total_dreams != expected_count:
        print("WARNING: Dream count mismatch!")
    if empty_reports > 0:
        print("WARNING: Some dreams have 0 words!")
    if missing_keys > 0:
        print("WARNING: Some dreams are missing required JSON keys!")

def main():
    # NB: i conteggi attesi sono quelli PRE-pulizia dei report vuoti; dopo
    # `data clean` il corpus scende a 1845 / 19431 e il warning e' atteso.
    verify_dataset(GOLD_INTERIM, 1855, is_gold=True)
    verify_dataset(SILVER_INTERIM, 19743, is_gold=False)
    print("\nVerifica completata.")


if __name__ == "__main__":
    main()
