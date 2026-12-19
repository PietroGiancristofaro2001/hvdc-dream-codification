#!/usr/bin/env python
"""Entrypoint unico del progetto.

    python run.py --help            elenca tutte le fasi disponibili
    python run.py eda run           esegue una singola fase
    python run.py all               esegue l'intera pipeline in ordine
"""

import argparse
import sys

#: fasi escluse da `run.py all`, con il motivo. Non sono opzionali: sono fasi
#: che richiedono qualcosa che l'esecuzione completa non deve pretendere.
#: L'intera pipeline deve restare eseguibile ovunque, senza rete ne' credenziali.
FUORI_DA_ALL = {
    ("eda", "tokens"): "richiede transformers, la rete e un token HuggingFace",
    ("final", "test"): "apre il test set: una volta sola, alla Sessione 18",
    # senza i riassunti del test scriverebbe un report vuoto che si dice congelato
    ("xai", "test"): "legge le spiegazioni sul test: dopo la Sessione 18",
}

#: la pipeline, in ordine di dipendenza. (gruppo, comando, descrizione, "modulo:funzione")
PIPELINE = [
    ("data", "parse", "XML DreamBank -> json per-collection + corpus csv",
     "hvdc.data.parse:main"),
    ("data", "clean", "rimuove i report vuoti (word_count == 0)",
     "hvdc.data.clean:main"),
    ("data", "verify", "controlli di integrita' sul corpus parsato",
     "hvdc.data.verify:main"),
    ("data", "dedup", "silver meno i sogni gold -> silver_clean.csv",
     "hvdc.data.dedup:main"),
    ("data", "split", "train/dev/test 65/15/20, e blocca il test",
     "hvdc.data.split:main"),
    ("data", "trainstats", "classi rare e cap liste, sul solo fold di train",
     "hvdc.data.train_stats:main"),
    ("eda", "run", "statistiche esplorative, plot ed eda_report.md",
     "hvdc.eda.analysis:main"),
    ("eda", "tokens", "lunghezze coi tokenizer reali -> tokenization_report.md",
     "hvdc.eda.tokenization:main"),
    ("eda", "lengths", "riapplica la regola sulle finestre alle misure salvate",
     "hvdc.eda.tokenization:ricalcola_scelta"),
    ("tapt", "holdout", "silver: 5% stratificato tenuto fuori dal pre-training",
     "hvdc.tapt.holdout:main"),
    ("tapt", "report", "curve e diagnosi del TAPT dai risultati -> tapt_report.md",
     "hvdc.tapt.report:main"),
    ("finetune", "report", "griglia, vincolo e confronto con la baseline sul dev -> finetune_report.md",
     "hvdc.finetune.report:main"),
    ("compute", "report", "ore di GPU per esperimento dalle storie dei run -> compute_report.md",
     "hvdc.reporting.calcolo:main"),
    ("xai", "dev", "fedelta' delle spiegazioni sul dev -> reports/xai_report.md",
     "hvdc.xai.report:main"),
    ("xai", "test", "fedelta' delle spiegazioni sul test -> reports/xai_report_test.md",
     "hvdc.xai.report:main_test"),
    ("selftrain", "campione", "silver: i 5.000 sogni del pilota, tetto per sognatore",
     "hvdc.selftrain.campione:main"),
    ("selftrain", "estensione", "silver: i 5.000 che portano il campione a 10.000, stesso tetto",
     "hvdc.selftrain.campione:main_estensione"),
    ("selftrain", "pesi", "fiducia nel teacher per categoria, dal dev -> results/selftrain/pesi_*",
     "hvdc.selftrain.pesi:main"),
    ("selftrain", "verifica", "la confidenza separa giusti e sbagliati sul dev? -> verifica_*",
     "hvdc.selftrain.verifica:main"),
    ("baseline", "format", "batch grezzi di Claude -> results/<modello>/predictions.csv",
     "hvdc.baseline.format:process_batches"),
    ("baseline", "evaluate", "metriche della baseline + reports/baseline_report.md",
     "hvdc.baseline.evaluate:main"),
    ("final", "dev", "valutazione finale provata sul dev -> reports/final_dev.md",
     "hvdc.final.valuta:main_dev"),
    ("final", "test", "valutazione finale sul test (Sessione 18) -> reports/final_test.md",
     "hvdc.final.valuta:main_test"),
]


def _resolve(target):
    """'pkg.mod:func' -> funzione chiamabile."""
    from importlib import import_module

    mod_name, func_name = target.split(":")
    return getattr(import_module(mod_name), func_name)


def _run(group, command):
    for g, c, desc, target in PIPELINE:
        if (g, c) == (group, command):
            print(f"\n>>> {g} {c}  -  {desc}")
            _resolve(target)()
            return
    raise SystemExit(f"comando sconosciuto: {group} {command}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Pipeline della tesi: HVdC dream coding.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Fasi disponibili, in ordine di pipeline:\n"
        + "\n".join(f"  {g:<9} {c:<9} {d}" for g, c, d, _ in PIPELINE)
        + "\n  all                 esegue tutte le fasi qui sopra, in ordine,\n"
        + "".join(f"                      tranne `{g} {c}`: {m}\n"
                 for (g, c), m in FUORI_DA_ALL.items()),
    )
    sub = parser.add_subparsers(dest="group", required=True, metavar="GRUPPO")

    for group in dict.fromkeys(g for g, _, _, _ in PIPELINE):
        cmds = [(c, d) for g, c, d, _ in PIPELINE if g == group]
        gp = sub.add_parser(group, help=", ".join(c for c, _ in cmds))
        gsub = gp.add_subparsers(dest="command", required=True, metavar="COMANDO")
        for c, d in cmds:
            gsub.add_parser(c, help=d)

    sub.add_parser("all", help="esegue l'intera pipeline in ordine")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.group == "all":
        for g, c, _, _ in PIPELINE:
            if (g, c) in FUORI_DA_ALL:
                print(f"\n--- saltato: {g} {c}  ({FUORI_DA_ALL[(g, c)]})")
                continue
            _run(g, c)
        print("\n=== pipeline completata ===")
        for (g, c), motivo in FUORI_DA_ALL.items():
            print(f"    non eseguito: `python run.py {g} {c}`  -  {motivo}")
    else:
        _run(args.group, args.command)


if __name__ == "__main__":
    sys.exit(main())
