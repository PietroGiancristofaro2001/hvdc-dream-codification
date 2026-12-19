"""Analisi esplorativa del corpus (Sessione 2 della roadmap)."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict

from hvdc.config import CATEGORIES
from hvdc.paths import (
    GOLD_CSV, SILVER_CLEAN_CSV, FIGURES_EDA, EDA_REPORT, RARE_CLASS_TARGETS, ensure_dirs,
)

PLOTS_DIR = FIGURES_EDA


def load_data():
    df_gold = pd.read_csv(GOLD_CSV)
    # silver_clean, non silver_corpus: quest'ultimo contiene il gold, quindi
    # descriverlo significherebbe descrivere un corpus che nessuna fase usa.
    df_silver = pd.read_csv(SILVER_CLEAN_CSV)
    
    # Parse json lists
    for cat in CATEGORIES + ["all_codes"]:
        df_gold[cat] = df_gold[cat].apply(json.loads)
        df_silver[cat] = df_silver[cat].apply(json.loads)
        
    return df_gold, df_silver

def compute_corpus_stats(df_gold, df_silver, report):
    report.write("## 1. Corpus-Level Stats\n\n")
    
    # Silver
    report.write("### Silver Corpus (deduplicated against gold)\n")
    report.write(f"- Total dreams: {len(df_silver)}\n")
    report.write(f"- Total collections: {df_silver['collection_name'].nunique()}\n")
    wc = df_silver['word_count']
    report.write(f"- Word Count: Mean={wc.mean():.1f}, Median={wc.median()}, Std={wc.std():.1f}, Min={wc.min()}, Max={wc.max()}, P5={wc.quantile(0.05)}, P95={wc.quantile(0.95)}\n\n")
    
    # Gold
    report.write("### Gold Corpus\n")
    report.write(f"- Total dreams: {len(df_gold)}\n")
    report.write(f"- Total collections: {df_gold['collection_name'].nunique()} (K=6)\n")
    
    cat_9 = df_gold[df_gold['is_9_category_only'] == True]
    cat_13 = df_gold[df_gold['is_9_category_only'] == False]
    report.write(f"- Dreams by annotation scope: 9-cat={len(cat_9)}, 13-cat={len(cat_13)}\n")
    
    wc_g = df_gold['word_count']
    report.write(f"- Word Count: Mean={wc_g.mean():.1f}, Median={wc_g.median()}, Std={wc_g.std():.1f}, Min={wc_g.min()}, Max={wc_g.max()}, P5={wc_g.quantile(0.05)}, P95={wc_g.quantile(0.95)}\n")
    
    all_codes_flat = [code for codes in df_gold['all_codes'] for code in codes]
    unique_codes = set(all_codes_flat)
    report.write(f"- Total occurrences of codes: {len(all_codes_flat)}\n")
    report.write(f"- Total UNIQUE HVdC codes: {len(unique_codes)}\n\n")
    
def category_prevalence(df_gold, report):
    report.write("## 2. Category Prevalence\n\n")
    
    prevalences = {}
    total = len(df_gold)
    for cat in CATEGORIES:
        # A dream has the category if len(cat) > 0
        has_cat = df_gold[cat].apply(lambda x: len(x) > 0).sum()
        pct = (has_cat / total) * 100
        prevalences[cat] = pct
        report.write(f"- **{cat.upper()}**: {pct:.2f}%\n")
        
    report.write("\n**Sanity Checks:**\n")
    report.write(f"- Confirm CHAR > 95%: {'YES' if prevalences['char'] > 95 else 'NO'} ({prevalences['char']:.2f}%)\n")
    report.write(f"- Confirm SEX < 12%: {'YES' if prevalences['sex'] < 12 else 'NO'} ({prevalences['sex']:.2f}%)\n")
    report.write(f"- Confirm GF < 10%: {'YES' if prevalences['gf'] < 10 else 'NO'} ({prevalences['gf']:.2f}%)\n")
    report.write(f"- Confirm SUCC/FAIL 15-25%: SUCC={prevalences['succ']:.2f}%, FAIL={prevalences['fail']:.2f}%\n\n")
    
    # Plot prevalence
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(prevalences.values()), y=list(prevalences.keys()), color="steelblue")
    plt.title("Category Prevalence (% of dreams with >= 1 code)")
    plt.savefig(PLOTS_DIR / "category_prevalence.png", bbox_inches='tight')
    plt.close()

def code_count_distribution(df_gold, report):
    report.write("## 3. Per-Category Code Count Distribution (conditioned on > 0)\n\n")
    
    stats_list = []
    for cat in CATEGORIES:
        counts = df_gold[cat].apply(len)
        non_zero = counts[counts > 0]
        if len(non_zero) > 0:
            stats = {
                "Category": cat.upper(),
                "Mean": non_zero.mean(),
                "Median": non_zero.median(),
                "Std": non_zero.std(),
                "Max": non_zero.max()
            }
            stats_list.append(stats)
            report.write(f"- **{cat.upper()}**: Mean={stats['Mean']:.2f}, Median={stats['Median']}, Std={stats['Std']:.2f}, Max={stats['Max']}\n")
    
    agg_counts = df_gold['agg'].apply(len)
    char_counts = df_gold['char'].apply(len)
    
    pct_agg_gt3 = (len(agg_counts[agg_counts > 3]) / len(df_gold)) * 100
    pct_char_gt5 = (len(char_counts[char_counts > 5]) / len(df_gold)) * 100
    
    report.write(f"\n- % of dreams with >3 AGG codes: {pct_agg_gt3:.2f}%\n")
    report.write(f"- % of dreams with >5 CHAR codes: {pct_char_gt5:.2f}%\n\n")

def char_analysis(df_gold, report):
    report.write("## 4. CHAR Code Frequency Analysis\n\n")
    
    char_codes = [c for codes in df_gold['char'] for c in codes]
    counter = Counter(char_codes)
    
    report.write(f"- Distinct CHAR codes: {len(counter)}\n")
    
    gt_10 = {k: v for k, v in counter.items() if v > 10}
    lt_3 = {k: v for k, v in counter.items() if v < 3}
    
    report.write(f"- Exact N codes with >10 occurrences: {len(gt_10)}\n")
    report.write(f"- Exact N codes with <3 occurrences (merge candidates): {len(lt_3)}\n")
    
    # Cumulative coverage
    total_chars = len(char_codes)
    top_50 = counter.most_common(50)
    cov_50 = sum([v for k, v in top_50]) / total_chars * 100
    report.write(f"- Cumulative coverage by top-50 codes: {cov_50:.2f}%\n\n")
    
    report.write("### Most frequent CHAR codes (Top 20)\n")
    for k, v in counter.most_common(20):
        report.write(f"  - {k}: {v}\n")
        
    report.write("### Least frequent CHAR codes (Sample of 10)\n")
    for k, v in list(counter.items())[-10:]:
        report.write(f"  - {k}: {v}\n")
    
    report.write("\n")
    
    # Plot log scale frequency
    freqs = sorted(list(counter.values()), reverse=True)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(freqs)+1), freqs)
    plt.yscale("log")
    plt.xlabel("Rank")
    plt.ylabel("Frequency (log scale)")
    plt.title("CHAR Code Frequency Distribution")
    plt.savefig(PLOTS_DIR / "char_freq_log.png", bbox_inches='tight')
    plt.close()

def inter_category_cooc(df_gold, report):
    report.write("## 5. Inter-Category Co-occurrence Matrix ( P(B|A) )\n\n")
    
    # Boolean mask: True if dream has at least 1 code for that category
    has_cat = {cat: df_gold[cat].apply(lambda x: len(x) > 0) for cat in CATEGORIES}
    
    matrix = pd.DataFrame(index=CATEGORIES, columns=CATEGORIES, dtype=float)
    
    for a in CATEGORIES:
        for b in CATEGORIES:
            prob_a = has_cat[a].sum()
            if prob_a > 0:
                prob_a_and_b = (has_cat[a] & has_cat[b]).sum()
                matrix.loc[a, b] = prob_a_and_b / prob_a
            else:
                matrix.loc[a, b] = 0.0
                
    report.write("Key values requested:\n")
    report.write(f"- P(EMOT|CHAR) = {matrix.loc['char', 'emot']:.4f}\n")
    report.write(f"- P(AGG|CHAR) = {matrix.loc['char', 'agg']:.4f}\n")
    report.write(f"- P(SEX|AGG) = {matrix.loc['agg', 'sex']:.4f}\n")
    report.write(f"- P(SUCC|GF) = {matrix.loc['gf', 'succ']:.4f}\n\n")
    
    # Plot matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Blues")
    plt.title("Inter-Category Co-occurrence Matrix P(B present | A present)")
    plt.xlabel("Category B")
    plt.ylabel("Category A")
    plt.savefig(PLOTS_DIR / "cooccurrence_matrix.png", bbox_inches='tight')
    plt.close()

def collection_stats(df_gold, report):
    report.write("## 6. Per-Collection Statistics\n\n")
    
    collections = df_gold['collection_name'].unique()
    
    for col in collections:
        subset = df_gold[df_gold['collection_name'] == col]
        report.write(f"### {col}\n")
        report.write(f"- N dreams: {len(subset)}\n")
        report.write(f"- Mean word count: {subset['word_count'].mean():.1f}\n")
        report.write(f"- Mean n_codes: {subset['n_codes'].mean():.1f}\n")
        
        # Distinct CHAR vocab
        char_codes = [c for codes in subset['char'] for c in codes]
        report.write(f"- Distinct CHAR vocabulary size: {len(set(char_codes))}\n")
        
        # Category %
        report.write("- Category prevalence (%):\n")
        for cat in CATEGORIES:
            pct = (subset[cat].apply(lambda x: len(x) > 0).sum() / len(subset)) * 100
            report.write(f"  - {cat.upper()}: {pct:.1f}%\n")
        report.write("\n")

def extract_slots_and_subclasses(df_gold, report):
    report.write("## 7. CHAR Slot-Level & Interaction Subclass Analysis\n\n")
    
    # CHAR SLOTS
    # Format typically: 1MKA
    char_codes = [c for codes in df_gold['char'] for c in codes]
    slot1, slot2, slot3, slot4 = [], [], [], []
    for c in char_codes:
        if len(c) == 4:
            slot1.append(c[0])
            slot2.append(c[1])
            slot3.append(c[2])
            slot4.append(c[3])
    
    def count_and_write(name, lst):
        c = Counter(lst)
        report.write(f"- **{name} Distribution**:\n")
        for k, v in c.most_common():
            report.write(f"  - {k}: {v}\n")
            
    count_and_write("CHAR Slot 1 (Count)", slot1)
    count_and_write("CHAR Slot 2 (Gender)", slot2)
    count_and_write("CHAR Slot 3 (Familiarity)", slot3)
    count_and_write("CHAR Slot 4 (Age)", slot4)
    report.write("\n")
    
    # Interactions: AGG, FRI, SEX format: "3>|1MKA|D"
    def subclass_dist(cat_name):
        codes_full = [c for codes in df_gold[cat_name.lower()] for c in codes]
        # The subclass is usually the number before the > or = (e.g. '3' in '3>')
        # or the first character
        subclasses = []
        for c in codes_full:
            parts = c.split('|')
            if len(parts) > 0:
                # take first character of the code part
                sub = parts[0][0] if len(parts[0]) > 0 else "?"
                subclasses.append(sub)
        return subclasses
        
    count_and_write("AGG Subclasses (DA1-DA8)", subclass_dist("agg"))
    count_and_write("FRI Subclasses (DF1-DF7)", subclass_dist("fri"))
    count_and_write("SEX Subclasses (DS1-DS5)", subclass_dist("sex"))
    report.write("\n")

def extract_rare_classes(df_gold, report):
    """Classi rare sul corpus intero: descrive il corpus, non tara nulla.

    Il test set e' incluso, quindi questi numeri non possono entrare in un
    iperparametro. La versione utilizzabile si misura sul solo fold di train:
    `hvdc/data/train_stats.py`, `python run.py data trainstats`.
    """
    report.write("## 8. Rare Class Identification\n\n")
    report.write("> Counted on the **whole corpus, test set included**. Descriptive "
                 "only — the figures that may inform a hyperparameter are measured "
                 "on the train fold alone, in "
                 "[`train_stats_report.md`](train_stats_report.md).\n\n")
    
    rare_targets = []
    
    # Global categories
    total_dreams = len(df_gold)
    for cat in CATEGORIES:
        has_cat = df_gold[cat].apply(lambda x: len(x) > 0).sum()
        pct = (has_cat / total_dreams) * 100
        
        if pct < 10 or has_cat < 20:
            rare_targets.append({
                "Type": "Category",
                "Name": cat.upper(),
                "Prevalence_%": pct,
                "Train_Examples": has_cat
            })
            
    # For subcategories like AGG levels, we will count exact instances. Since we don't have the exact "number of dreams" easily without looping, we approximate it.
    
    df_rare = pd.DataFrame(rare_targets)
    df_rare.to_csv(RARE_CLASS_TARGETS, index=False)
    
    report.write("Rare classes exported to `rare_class_targets.csv`.\n")
    if len(df_rare) > 0:
        report.write("Identified rare global categories:\n")
        for _, row in df_rare.iterrows():
            report.write(f"- {row['Name']}: {row['Prevalence_%']:.2f}% (approx {row['Train_Examples']} dreams)\n")
    report.write("\n")

def correlation_analysis(df_gold, report):
    report.write("## 9. Correlation Analysis (Word Count vs N_Codes)\n\n")
    
    wc = df_gold['word_count']
    nc = df_gold['n_codes']
    
    corr = wc.corr(nc)
    report.write(f"- Pearson Correlation (word_count, n_codes): {corr:.4f}\n\n")
    
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=wc, y=nc, alpha=0.5, color='purple')
    plt.title(f"Word Count vs N Codes (r = {corr:.2f})")
    plt.xlabel("Word Count")
    plt.ylabel("Number of HVdC Codes")
    plt.savefig(PLOTS_DIR / "correlation_wc_ncodes.png", bbox_inches='tight')
    plt.close()

def main():
    print("Loading data...")
    df_gold, df_silver = load_data()
    
    ensure_dirs()
    report_path = EDA_REPORT
    
    with open(report_path, "w", encoding="utf-8") as report:
        report.write("# HVdC Exploratory Data Analysis Report\n\n")
        
        print("Computing corpus stats...")
        compute_corpus_stats(df_gold, df_silver, report)
        
        print("Computing category prevalence...")
        category_prevalence(df_gold, report)
        
        print("Computing code distributions...")
        code_count_distribution(df_gold, report)
        
        print("Analyzing CHAR codes...")
        char_analysis(df_gold, report)
        
        print("Computing co-occurrence matrix...")
        inter_category_cooc(df_gold, report)
        
        print("Computing collection stats...")
        collection_stats(df_gold, report)
        
        print("Extracting slot-level analysis...")
        extract_slots_and_subclasses(df_gold, report)
        
        print("Identifying rare classes...")
        extract_rare_classes(df_gold, report)
        
        print("Running correlation analysis...")
        correlation_analysis(df_gold, report)
        
        # l'analisi di tokenizzazione vive in un report separato: richiede
        # transformers e la rete, mentre questo modulo gira ovunque
        report.write(
            "\n## Tokenization\n\n"
            "In un report a parte, perche' richiede i tokenizer reali: "
            "[tokenization_report.md](tokenization_report.md), "
            "rigenerabile con `python run.py eda tokens`.\n")

    print(f"EDA completata! Report salvato in {report_path}")

if __name__ == "__main__":
    main()
