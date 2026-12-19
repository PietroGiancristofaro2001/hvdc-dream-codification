"""Il report del fine-tuning su dev (Sessioni 13 e 14): `python run.py finetune report`.

Legge solo cio' che i run hanno lasciato in `results/finetune/`: le storie della
griglia, `dev_metrics.json` con la scelta e il confronto libero/vincolato, e le
predizioni sul dev del checkpoint scelto. Gira ovunque, senza GPU.

Il confronto con la baseline si fa su un insieme solo per tutti i sistemi: il
dev **meno i sogni usati come esempi few-shot** dalla skill della baseline. La
baseline li ha visti con la loro codifica gold nel prompt, e contarli le
regalerebbe punti; toglierli a lei sola renderebbe gli insiemi diversi.
"""

import json

import pandas as pd

from hvdc.config import CATEGORIES, SEED
from hvdc.finetune import griglia as G
from hvdc.finetune import train as T
from hvdc.baseline.evaluate import fewshot_ids
from hvdc.paths import REPORTS, RESULTS

FINETUNE = RESULTS / "finetune"
METRICHE = FINETUNE / "dev_metrics.json"
PREDIZIONI = FINETUNE / "predizioni"
REPORT = REPORTS / "finetune_report.md"

#: le quattro categorie con meno positivi nel dev: l'analisi di sensibilita'
#: dice quanto della Macro F1 dipende da loro
RARE = ("sex", "succ", "gf", "fail")
SOGLIA_PRECISIONE = 0.10   # roadmap, Sessione 13: il contingente dell'ablazione di precisione
N_BOOT = 1000


def gold_dev():
    from hvdc.data.split import load_split
    from hvdc.eval.report import load_gold

    g = load_gold()
    return g[g.dream_id.isin(set(load_split("dev")))].set_index("dream_id")


def conteggi_finetune(nome, gold, escludi=()):
    """I conteggi per sogno delle predizioni salvate di un sistema fine-tunato."""
    from hvdc.eval.metrics import dream_counts

    pred = json.loads((PREDIZIONI / f"{nome}.json").read_text(encoding="utf-8"))
    return {p["dream_id"]: dream_counts({c: gold.at[p["dream_id"], c] for c in CATEGORIES},
                                        p["codici"], bool(gold.at[p["dream_id"], "is_9_category_only"]))
            for p in pred if p["dream_id"] not in escludi}


def conteggi_baseline(gold, escludi=()):
    from hvdc.eval.metrics import dream_counts
    from hvdc.eval.report import load_predictions

    pred = load_predictions("baseline").set_index("dream_id")
    out = {}
    for d in gold.index:
        if d in escludi:
            continue
        p = {c: pred.at[d, c] for c in CATEGORIES} if d in pred.index else {}
        out[d] = dream_counts({c: gold.at[d, c] for c in CATEGORIES}, p,
                              bool(gold.at[d, "is_9_category_only"]))
    return out


def macro_senza_rare(agg):
    f = {c: v for c, v in agg["per_category"].items() if c not in RARE}
    return sum(f.values()) / len(f) if f else 0.0


def bootstrap_appaiato(a, b, ids, n=N_BOOT, seed=0):
    """Intervallo al 95 % della differenza di Macro F1 a - b, ricampionando gli
    stessi sogni per i due sistemi: e' l'unita' indipendente, e appaiare toglie
    la variabilita' dovuta a quali sogni capitano."""
    import random

    from hvdc.eval.metrics import aggregate

    rng = random.Random(seed)
    ids = list(ids)
    diff = []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        diff.append(aggregate([a[i] for i in s])["macro_f1"]
                    - aggregate([b[i] for i in s])["macro_f1"])
    diff.sort()
    return diff[int(0.025 * n)], diff[min(int(0.975 * n), n - 1)]


def _f(x):
    return "—" if x is None else f"{x:.3f}"


def sezione_griglia(run, metriche):
    L = ["## La griglia B", "",
         "Macro F1 sul dev intero (276 sogni) all'epoca migliore di ogni run. "
         "In grassetto la configurazione scelta dalle regole di "
         "`hvdc/finetune/griglia.py`.", ""]
    for (chiave, cond), runs in sorted(run.items()):
        scelta = metriche.get(f"{chiave}_{cond}", {})
        L += [f"### {chiave} — {cond}", "",
              "| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |",
              "|---|---|---|---|---|---|---|"]
        for (lr, r), s in sorted(runs.items(), key=lambda x: (x[0][1], -x[0][0])):
            e = T.migliore(s)
            v = next(x for x in s if x["epoca"] == e)
            norme = [x["norma_grad_max"] for x in s if x.get("norma_grad_max") is not None]
            b = "**" if (scelta.get("lr"), scelta.get("r")) == (lr, r) else ""
            norma = f"{max(norme):.1f}" if norme else "—"
            L.append(f"| {b}{lr:g}{b} | {r} | {e} / {len(s)} | {b}{v['macro_f1_dev']:.3f}{b} | "
                     f"{v['micro_f1_dev']:.3f} | {v['non_parsati']} | {norma} |")
        L.append("")
    return L


def sezione_vincolo(metriche):
    L = ["## Decodifica libera contro vincolata", "",
         "Sul checkpoint scelto, stessi sogni. Ipotesi registrata prima del run: il "
         "vincolo non migliora la Macro F1 ([F3](../docs/findings.md)). "
         "\"Libero, rigenerato\" e' la stessa generazione libera ripetuta: la "
         "differenza dalla colonna precedente e' il non determinismo della "
         "generazione, non del modello.", "",
         "| modello | Macro F1 libero (selezione) | libero, rigenerato | vincolato | vincolato − libero |",
         "|---|---|---|---|---|"]
    for k, m in metriche.items():
        v = m.get("vincolo")
        if not v:
            continue
        L.append(f"| {k} | {m['macro_f1_dev']:.4f} | {v['libero']['macro_f1']:.4f} | "
                 f"{v['vincolato']['macro_f1']:.4f} | {v['delta_macro_f1']:+.4f} |")
    return L + [""]


def sezione_confronto(gold, metriche):
    from hvdc.eval.metrics import aggregate, bootstrap_ci

    esclusi = fewshot_ids() & set(gold.index)
    base = conteggi_baseline(gold, esclusi)
    ids = sorted(base)
    sistemi = {"baseline (Sonnet 4.6 + skill)": base}
    for k in metriche:
        if (PREDIZIONI / f"{k}.json").exists():
            sistemi[k] = conteggi_finetune(k, gold, esclusi)
    for nome, c in sistemi.items():
        if sorted(c) != ids:
            raise RuntimeError(f"{nome}: i sogni non coincidono con quelli della baseline")

    agg = {n: aggregate([c[i] for i in ids]) for n, c in sistemi.items()}
    L = ["## Confronto con la baseline", "",
         f"Dev meno {len(esclusi)} sogno/i few-shot della baseline "
         f"({', '.join(sorted(esclusi))}): **{len(ids)} sogni**, gli stessi per tutti. "
         "Intervalli bootstrap al 95 % sui sogni. La differenza dalla baseline e' "
         "appaiata: stessi sogni ricampionati per i due sistemi.", "",
         "| sistema | Macro F1 [IC 95 %] | Micro F1 | Macro F1 senza le 4 rare | Δ Macro F1 dalla baseline [IC 95 %] |",
         "|---|---|---|---|---|"]
    for n, c in sistemi.items():
        _, lo, hi = bootstrap_ci([c[i] for i in ids], lambda a: a["macro_f1"], n_resamples=N_BOOT)
        if c is base:
            delta = "—"
        else:
            dlo, dhi = bootstrap_appaiato(c, base, ids)
            delta = f"{agg[n]['macro_f1'] - agg[next(iter(agg))]['macro_f1']:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        L.append(f"| {n} | {agg[n]['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] | "
                 f"{agg[n]['micro_f1']:.3f} | {macro_senza_rare(agg[n]):.3f} | {delta} |")

    nomi = list(sistemi)
    L += ["", f"Le 4 rare sono {', '.join(RARE)}: insieme meno positivi di ognuna "
          "delle altre categorie. La colonna dice quanto della Macro F1 dipende da loro.", "",
          "### F1 per categoria", "",
          "| categoria | " + " | ".join(nomi) + " |",
          "|---|" + "---|" * len(nomi)]
    for cat in CATEGORIES:
        L.append(f"| {cat} | " + " | ".join(_f(agg[n]["per_category"].get(cat)) for n in nomi) + " |")

    migliore = max((n for n in nomi[1:]), key=lambda n: agg[n]["macro_f1"], default=None)
    if migliore:
        gap = agg[nomi[0]]["macro_f1"] - agg[migliore]["macro_f1"]
        scatta = gap > SOGLIA_PRECISIONE
        L += ["", "### Il contingente dell'ablazione di precisione", "",
              f"Scatta se il migliore fine-tunato resta oltre {SOGLIA_PRECISIONE * 100:.0f} punti "
              f"di Macro F1 sotto la baseline sul dev. Migliore: {migliore}, "
              f"{agg[migliore]['macro_f1']:.3f} contro {agg[nomi[0]]['macro_f1']:.3f}: "
              f"**{'scatta' if scatta else 'non scatta'}**."]

    # la controprova: le predizioni salvate devono ridare la Macro F1 registrata
    L += ["", "### Controprova", "",
          "Macro F1 sul dev intero ricalcolata dalle predizioni salvate, contro quella "
          "registrata dal run all'epoca scelta. Devono coincidere.", "",
          "| modello | registrata | ricalcolata |", "|---|---|---|"]
    for k, m in metriche.items():
        if (PREDIZIONI / f"{k}.json").exists():
            r = aggregate(list(conteggi_finetune(k, gold).values()))["macro_f1"]
            L.append(f"| {k} | {m['macro_f1_dev']:.4f} | {r:.4f} |")
    return L + [""]


def storie_semi(metriche):
    """{(modello, condizione): {seme: voce dell'epoca migliore}} per la
    configurazione scelta, seme 42 compreso (dalla scelta registrata)."""
    import re

    from hvdc.tapt.train import nome_lr

    out = {}
    for chiave_m, m in metriche.items():
        if "vincolo" not in m:
            continue
        k, cond = chiave_m.rsplit("_", 1)
        voci = {SEED: {"macro_f1_dev": m["macro_f1_dev"], "epoca": m["epoca"]}}
        schema = re.compile(rf"storia_{k}_{cond}_{re.escape(nome_lr(m['lr']))}_r{m['r']}_s(\d+)\.json$")
        for f in sorted((FINETUNE / "semi").glob(f"storia_{k}_{cond}_*.json")):
            trovato = schema.search(f.name)
            if not trovato:
                continue
            storia = json.loads(f.read_text(encoding="utf-8"))
            e = T.migliore(storia)
            if e is not None:
                v = next(x for x in storia if x["epoca"] == e)
                voci[int(trovato.group(1))] = {"macro_f1_dev": v["macro_f1_dev"], "epoca": e}
        out[(k, cond)] = voci
    return out


def sezione_semi(semi):
    import statistics

    if not any(len(v) > 1 for v in semi.values()):
        return []
    L = ["## Variabilita' fra semi", "",
         "La configurazione scelta riaddestrata con i semi " + ", ".join(
             str(x) for x in (SEED, *T.SEMI_EXTRA)) + ": Macro F1 sul dev all'epoca "
         "migliore di ciascun run, scelta sul dev come per il seme 42. Si riporta la "
         "media, mai il seme migliore.", "",
         "| modello | condizione | " + " | ".join(f"seme {x}" for x in (SEED, *T.SEMI_EXTRA))
         + " | media ± sd | semi |",
         "|---|---|" + "---|" * (len(T.SEMI_EXTRA) + 3)]
    for (k, cond), voci in sorted(semi.items()):
        valori = [v["macro_f1_dev"] for v in voci.values()]
        sd = f"{statistics.stdev(valori):.3f}" if len(valori) > 1 else "—"
        L.append(f"| {k} | {cond} | " + " | ".join(
            f"{voci[x]['macro_f1_dev']:.3f}" if x in voci else "…" for x in (SEED, *T.SEMI_EXTRA))
            + f" | {statistics.mean(valori):.3f} ± {sd} | {len(valori)} |")
    return L + [""]


def sezione_ablazione(run, metriche, semi, gold):
    """Col TAPT contro senza, per modello, sulle configurazioni scelte da due
    griglie identiche. La regola dei semi extra e' quella fissata prima di vedere
    i numeri (knowledge_base §9): se la differenza sta sotto circa due deviazioni
    standard fra semi, l'ablazione prende anche lei cinque semi."""
    import statistics

    from hvdc.eval.metrics import aggregate

    modelli = sorted({k for k, cond in run if cond == "base"})
    if not modelli:
        return []
    L = ["## Ablazione del TAPT", "",
         "Stessa griglia B, stesse regole, partendo dal modello base invece che dai pesi "
         "col TAPT. Dev intero. Se la griglia senza TAPT non e' ancora chiusa, la colonna "
         "riporta il migliore finora, segnato come provvisorio.", "",
         "| modello | col TAPT | senza TAPT | Δ (TAPT − base) [IC 95 %] | sd fra semi (TAPT) | semi extra all'ablazione |",
         "|---|---|---|---|---|---|"]
    for k in modelli:
        t = metriche.get(f"{k}_tapt")
        b = metriche.get(f"{k}_base")
        if b and "vincolo" in b:
            vb, prov = b["macro_f1_dev"], ""
        else:
            vb = max(G.punteggio(s) for (kk, cond), runs in run.items()
                     if (kk, cond) == (k, "base") for s in runs.values())
            prov = " (provvisorio)"
        delta = t["macro_f1_dev"] - vb
        ic = ""
        if (PREDIZIONI / f"{k}_tapt.json").exists() and (PREDIZIONI / f"{k}_base.json").exists() and not prov:
            a_, b_ = conteggi_finetune(f"{k}_tapt", gold), conteggi_finetune(f"{k}_base", gold)
            ids = sorted(set(a_) & set(b_))
            lo, hi = bootstrap_appaiato(a_, b_, ids)
            delta = aggregate([a_[i] for i in ids])["macro_f1"] - aggregate([b_[i] for i in ids])["macro_f1"]
            ic = f" [{lo:+.3f}, {hi:+.3f}]"
        valori = [v["macro_f1_dev"] for v in semi.get((k, "tapt"), {}).values()]
        if len(valori) >= 3:
            sd = statistics.stdev(valori)
            regola = "si'" if abs(delta) < 2 * sd else "no"
            sd_txt = f"{sd:.3f} ({len(valori)} semi)"
        else:
            regola, sd_txt = "in attesa dei semi", "—"
        L.append(f"| {k} | {t['macro_f1_dev']:.3f} | {vb:.3f}{prov} | {delta:+.3f}{ic} | {sd_txt} | {regola} |")
    return L + [""]


def sezione_cv():
    """La cross-validation a 5 fold su train + dev (Sessione 14): per fold, e
    sulle predizioni fuori fold messe insieme, con le differenze appaiate."""
    import statistics

    from hvdc.data.split import load_split
    from hvdc.eval.metrics import aggregate, dream_counts
    from hvdc.eval.report import load_gold

    cartella = FINETUNE / "cv"
    modelli = [k for k in ("gemma3", "t5gemma2", "gemma4")
               if all((cartella / f"storia_{k}_fold{f}.json").exists() for f in range(5))]
    if not modelli:
        return []
    per_fold = {k: [json.loads((cartella / f"storia_{k}_fold{f}.json").read_text(encoding="utf-8"))[-1]["macro_f1_dev"]
                    for f in range(5)] for k in modelli}
    L = ["## Cross-validation a 5 fold (train + dev)", "",
         "Configurazioni congelate dalla griglia col TAPT, epoche fisse, valutata solo "
         "l'ultima; un seme per fold, lo stesso per i tre modelli. Il test non c'entra. "
         "Non annidata: misura quanto la classifica regge al cambio di split, non una "
         "stima imparziale del punteggio (Cawley & Talbot, 2010).", "",
         "| modello | " + " | ".join(f"fold {f}" for f in range(5)) + " | media ± sd |",
         "|---|" + "---|" * 6]
    for k in modelli:
        v = per_fold[k]
        L.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v)
                 + f" | {statistics.mean(v):.3f} ± {statistics.stdev(v):.3f} |")

    gold = load_gold()
    gold = gold[gold.dream_id.isin(set(load_split("train")) | set(load_split("dev")))].set_index("dream_id")
    fuori = {}
    for k in modelli:
        c = {}
        for f in range(5):
            for p in json.loads((cartella / f"predizioni_{k}_fold{f}.json").read_text(encoding="utf-8")):
                d = p["dream_id"]
                c[d] = dream_counts({x: gold.at[d, x] for x in CATEGORIES}, p["codici"],
                                    bool(gold.at[d, "is_9_category_only"]))
        fuori[k] = c
    ids = sorted(set.intersection(*(set(c) for c in fuori.values())))
    L += ["", f"### Differenze appaiate ({len(ids)} sogni fuori fold)", "",
          "L'intervallo ricampiona i sogni, non gli addestramenti: dice quanto la "
          "differenza dipende da quali sogni capitano, non quanto cambierebbe "
          "riaddestrando. La variabilita' fra addestramenti e' la colonna per fold, "
          "e la misurano i cinque semi.", "",
          "| confronto | vinti / 5 fold | Δ media per fold ± sd | Δ Macro F1 fuori fold [IC 95 %] |",
          "|---|---|---|---|"]
    coppie = [("t5gemma2", "gemma3"), ("gemma4", "t5gemma2"), ("gemma4", "gemma3")]
    for a, b in coppie:
        if a not in fuori or b not in fuori:
            continue
        d = [x - y for x, y in zip(per_fold[a], per_fold[b])]
        tot = (aggregate([fuori[a][i] for i in ids])["macro_f1"]
               - aggregate([fuori[b][i] for i in ids])["macro_f1"])
        lo, hi = bootstrap_appaiato(fuori[a], fuori[b], ids)
        L.append(f"| {a} − {b} | {sum(x > 0 for x in d)} | {statistics.mean(d):+.3f} ± "
                 f"{statistics.stdev(d):.3f} | {tot:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    return L + [""]


def scrivi():
    if not METRICHE.exists():
        raise SystemExit(f"{METRICHE} assente: la griglia non e' ancora stata chiusa")
    metriche = json.loads(METRICHE.read_text(encoding="utf-8"))
    run = G.carica_run()
    gold = gold_dev()
    L = ["# Fine-tuning: risultati sul dev", "",
         "Generato da `python run.py finetune report` a partire da `results/finetune/`. "
         "Non modificare a mano.", "",
         "Scheda di tutti i run: " + ", ".join(sorted({m["scheda"] for m in metriche.values()})) + ".",
         f"La griglia usa un seme solo ({SEED}); la variabilita' fra semi si misura "
         "sulle configurazioni scelte, nella sezione dedicata.", ""]
    L += sezione_griglia(run, metriche)
    L += sezione_vincolo(metriche)
    L += sezione_confronto(gold, metriche)
    semi = storie_semi(metriche)
    L += sezione_ablazione(run, metriche, semi, gold)
    L += sezione_semi(semi)
    L += sezione_cv()
    REPORT.write_text("\n".join(L), encoding="utf-8")
    return REPORT


def main():
    print(f"report in {scrivi()}")


if __name__ == "__main__":
    main()
