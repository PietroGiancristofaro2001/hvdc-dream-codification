"""Rimuove dal corpus silver i sogni che compaiono anche nel gold.

Perche' serve. L'export pubblico di DreamBank non e' disgiunto: tutti i 1.845
sogni annotati sono anche dentro i 19.431 non annotati. Pre-addestrare sul
silver cosi' com'e' significa far leggere al modello il testo del proprio test
set, e in fase di self-training fargli pseudo-etichettare sogni che ha gia'
memorizzato.

Come si confrontano. Non sui `dream_id`: cinque collection su sei li
condividono tra i due export, ma "Barb Sanders: baseline" no -- nel silver e'
"Barb Sanders" con identificativi diversi, e un join sugli id perderebbe
silenziosamente quei 250 sogni. Il confronto e' quindi sul testo normalizzato.

La normalizzazione ignora anche gli spazi: un sogno (`norms-m_0174`) differisce
tra i due export solo per uno spazio mancante a meta' parola. Ignorare gli
spazi lo recupera restando un confronto esatto -- nessuna soglia di
similarita' da scegliere e da giustificare. E' sicuro perche' verificato: la
chiave senza spazi non fonde nessuna coppia di sogni gold distinti.
"""

import re
import unicodedata

import pandas as pd

from hvdc.paths import GOLD_CSV, SILVER_CSV, SILVER_CLEAN_CSV, SILVER_DEDUP_LOG


def text_key(text) -> str:
    """Chiave di confronto tra i due export.

    Minuscolo, accenti decomposti, tutto cio' che non e' alfanumerico rimosso,
    spazi inclusi. Due sogni con la stessa chiave sono lo stesso sogno.
    """
    t = unicodedata.normalize("NFKD", str(text)).lower()
    return re.sub(r"[^a-z0-9]", "", t)


def deduplicate(gold: pd.DataFrame, silver: pd.DataFrame):
    """Restituisce (silver_pulito, righe_rimosse) con la colonna `key` annessa."""
    gold = gold.assign(key=gold["text"].map(text_key))
    silver = silver.assign(key=silver["text"].map(text_key))

    in_gold = silver["key"].isin(set(gold["key"]))
    internal = ~in_gold & silver.duplicated("key", keep="first")

    removed = silver[in_gold | internal].assign(
        reason=lambda d: ["gold" if g else "silver-interno"
                          for g in d["key"].isin(set(gold["key"]))]
    )
    return silver[~(in_gold | internal)].drop(columns="key"), removed


def _write_log(removed: pd.DataFrame, gold: pd.DataFrame) -> None:
    """Elenca ogni riga rimossa e il sogno gold corrispondente, per l'audit."""
    gold_by_key = (gold.assign(key=gold["text"].map(text_key))
                       .drop_duplicates("key").set_index("key"))

    with open(SILVER_DEDUP_LOG, "w", encoding="utf-8") as f:
        f.write("Righe rimosse da silver_corpus.csv per produrre silver_clean.csv\n")
        f.write("=" * 70 + "\n")
        f.write("silver_id | collection silver | motivo | gold_id | collection gold\n\n")
        for _, r in removed.iterrows():
            g = gold_by_key.loc[r["key"]] if r["key"] in gold_by_key.index else None
            gid = g["dream_id"] if g is not None else "-"
            gcol = g["collection_name"] if g is not None else "-"
            f.write(f"{r['dream_id']} | {r['collection_name']} | "
                    f"{r['reason']} | {gid} | {gcol}\n")


def main():
    gold = pd.read_csv(GOLD_CSV)
    silver = pd.read_csv(SILVER_CSV)

    clean, removed = deduplicate(gold, silver)
    clean.to_csv(SILVER_CLEAN_CSV, index=False)
    _write_log(removed, gold)

    n_gold_found = (removed["reason"] == "gold").sum()
    n_internal = (removed["reason"] == "silver-interno").sum()

    print(f"gold                  {len(gold):>6}")
    print(f"silver di partenza    {len(silver):>6}")
    print(f"  rimossi (nel gold)  {n_gold_found:>6}  "
          f"({n_gold_found / len(gold):.1%} del gold ritrovato nel silver)")
    print(f"  rimossi (dup. int.) {n_internal:>6}")
    print(f"silver_clean          {len(clean):>6}  "
          f"sogni genuinamente non annotati")

    if n_gold_found < len(gold):
        print(f"\nATTENZIONE: {len(gold) - n_gold_found} sogni gold non ritrovati "
              f"nel silver. Verificare prima di usare silver_clean.")

    print(f"\nscritto {SILVER_CLEAN_CSV}")
    print(f"log delle rimozioni in {SILVER_DEDUP_LOG}")


if __name__ == "__main__":
    main()
