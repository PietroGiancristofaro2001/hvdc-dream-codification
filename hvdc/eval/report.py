"""Valutazione di un modello e produzione dei report.

Indipendente dal modello: baseline e fine-tuned usano lo stesso percorso, cosi'
i confronti dell'ablation sono per costruzione omogenei. Per ogni modello produce

    results/<modello>/metrics_summary.json     numeri aggregati, la tabella di tesi
    results/<modello>/metrics_per_dream.csv    dettaglio per sogno, per l'error analysis
    reports/<modello>_report.md                versione leggibile
"""

from __future__ import annotations

import json

import pandas as pd

from hvdc.config import CATEGORIES, MODEL_LABELS
from hvdc.eval.codes import COMPONENTS
from hvdc.eval.metrics import (
    PRF, Evaluation, annotated_categories, bootstrap_ci, consistency, dream_counts,
)
from hvdc.paths import (
    GOLD_CSV,
    ensure_dirs,
    model_metrics_per_dream,
    model_metrics_summary,
    model_predictions,
    model_report,
)


def _parse_lists(df: pd.DataFrame) -> pd.DataFrame:
    for c in CATEGORIES:
        df[c] = df[c].apply(lambda x: json.loads(x) if isinstance(x, str) else (x or []))
    return df


def load_gold() -> pd.DataFrame:
    return _parse_lists(pd.read_csv(GOLD_CSV))


def load_predictions(model: str) -> pd.DataFrame:
    return _parse_lists(pd.read_csv(model_predictions(model)))


def align(gold: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Allinea predizioni e gold, riportando gli scarti invece di nasconderli.

    Le predizioni con un `dream_id` inesistente vanno segnalate: nella baseline
    sono nove identificativi inventati dal modello, che un semplice inner join
    farebbe sparire senza lasciare traccia.
    """
    gid, pid = set(gold.dream_id), set(pred.dream_id)
    coverage = {
        "gold_dreams": len(gid),
        "predicted_dreams": len(pid),
        "missing_predictions": sorted(gid - pid),
        "unknown_dream_ids": sorted(pid - gid),
    }
    merged = gold.merge(pred, on="dream_id", suffixes=("_gold", "_pred"))
    return merged, coverage


def _codes(row, suffix: str) -> dict[str, list[str]]:
    return {c: row[f"{c}_{suffix}"] for c in CATEGORIES}


def evaluate_model(merged: pd.DataFrame, compute_relaxed: bool = True) -> dict[str, Evaluation]:
    """Valuta l'insieme e le sue fette: per collection e per scope di annotazione."""
    slices: dict[str, Evaluation] = {"overall": Evaluation(compute_relaxed=compute_relaxed)}
    for _, row in merged.iterrows():
        gold, pred = _codes(row, "gold"), _codes(row, "pred")
        is9 = bool(row["is_9_category_only"])
        keys = ["overall", f"collection:{row['collection_name']}", "scope:9cat" if is9 else "scope:13cat"]
        for k in keys:
            slices.setdefault(k, Evaluation(compute_relaxed=compute_relaxed)).add_dream(gold, pred, is9)
    return slices


def per_dream_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Metriche per singolo sogno, per l'analisi degli errori."""
    rows = []
    for _, row in merged.iterrows():
        is9 = bool(row["is_9_category_only"])
        cats = annotated_categories(is9)
        gold, pred = _codes(row, "gold"), _codes(row, "pred")
        overall = PRF()
        rec = {"dream_id": row["dream_id"], "collection": row["collection_name"], "is_9_cat": is9}
        for c in cats:
            m = PRF().add(gold[c], pred[c])
            overall.merge(m)
            rec[f"{c}_f1"] = round(m.f1, 6) if m.has_data else None
        v, t = consistency({c: pred[c] for c in cats})
        rec.update(
            n_gold=sum(len(gold[c]) for c in cats),
            n_pred=sum(len(pred[c]) for c in cats),
            precision=round(overall.precision, 6),
            recall=round(overall.recall, 6),
            f1=round(overall.f1, 6),
            exact_match=int(all(sorted(gold[c]) == sorted(pred[c]) for c in cats)),
            hcs=round(v / t, 6) if t else 1.0,
        )
        rows.append(rec)
    return pd.DataFrame(rows)


def confidence_intervals(merged: pd.DataFrame, n_resamples: int = 1000) -> dict:
    """Intervalli bootstrap sulle metriche principali e sulle F1 di categoria.

    Con le categorie rare a poche decine di istanze positive, il punto da solo
    non basta a confrontare due modelli: l'ampiezza dell'intervallo dice quale
    differenza e' effettivamente rilevabile.
    """
    counts = [dream_counts(_codes(r, "gold"), _codes(r, "pred"), bool(r["is_9_category_only"]))
              for _, r in merged.iterrows()]
    out = {}
    for name in ("macro_f1", "micro_f1", "exact_match"):
        v, lo, hi = bootstrap_ci(counts, (lambda k: lambda a: a[k])(name), n_resamples=n_resamples)
        out[name] = {"value": round(v, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)}
    out["per_category"] = {}
    for c in CATEGORIES:
        if not any(c in x["cats"] for x in counts):
            continue
        v, lo, hi = bootstrap_ci(counts, (lambda k: lambda a: a["per_category"].get(k, 0.0))(c),
                                 n_resamples=n_resamples)
        out["per_category"][c] = {"f1": round(v, 6), "ci_low": round(lo, 6),
                                  "ci_high": round(hi, 6), "ci_width": round(hi - lo, 6)}
    return out


def build_summary(model: str, slices: dict[str, Evaluation], coverage: dict, **extra) -> dict:
    ev = slices["overall"]
    return {
        "model": model,
        "label": MODEL_LABELS.get(model, model),
        "coverage": {
            **{k: v for k, v in coverage.items() if not isinstance(v, list)},
            "missing_predictions": len(coverage["missing_predictions"]),
            "unknown_dream_ids": coverage["unknown_dream_ids"],
        },
        **ev.as_dict(),
        "by_collection": {
            k.split(":", 1)[1]: {
                "n_dreams": s.n_dreams,
                "macro_f1": round(s.macro_f1, 6),
                "micro_f1": round(s.overall.f1, 6),
                "exact_match": round(s.exact_match, 6),
            }
            for k, s in sorted(slices.items()) if k.startswith("collection:")
        },
        "by_scope": {
            k.split(":", 1)[1]: {
                "n_dreams": s.n_dreams,
                "macro_f1": round(s.macro_f1, 6),
                "micro_f1": round(s.overall.f1, 6),
            }
            for k, s in sorted(slices.items()) if k.startswith("scope:")
        },
        **extra,
    }


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.4f}"


def write_report(model: str, summary: dict, ev: Evaluation, variants: dict | None = None) -> None:  # noqa: C901
    """Scrive la versione leggibile del riassunto."""
    o = summary["overall"]
    L = [
        f"# {summary['label']} — evaluation report",
        "",
        f"Valutati **{summary['n_dreams']}** sogni. Generato da `python run.py {model} evaluate`.",
        "",
        *([f"Esclusi da gold e predizioni: {', '.join(summary['excluded_dreams'])} "
           "(gli esempi few-shot della skill: il modello li ha visti risolti).", ""]
          if summary.get("excluded_dreams") else []),
        "## Metriche principali",
        "",
        "| Metrica | Valore |",
        "|---|---|",
        f"| **Macro F1** (corpus-level, primaria) | **{o['macro_f1']:.4f}** |",
        f"| Micro F1 | {o['micro_f1']:.4f} |",
        f"| Precision | {o['precision']:.4f} |",
        f"| Recall | {o['recall']:.4f} |",
        f"| Exact match | {o['exact_match']:.4f} |",
        f"| HCS — riferimenti validi | {o['hcs']:.4f} |",
        f"| HCS — sogni senza violazioni | {o['hcs_clean_rate']:.4f} |",
        f"| Codici conformi alla grammatica | {o['parse_rate']:.4f} |",
        "",
    ]
    ci_main = summary.get("confidence_intervals") or {}
    if ci_main:
        L += ["Intervalli di confidenza bootstrap al 95%, ricampionando i **sogni** — l'unita'",
              "indipendente — non i singoli codici.", "",
              "| Metrica | Valore | IC 95% |", "|---|---|---|"]
        for k in ("macro_f1", "micro_f1", "exact_match"):
            b = ci_main.get(k)
            if b:
                L.append(f"| {k} | {b['value']:.4f} | [{b['ci_low']:.4f}, {b['ci_high']:.4f}] |")
        L.append("")

    if variants:
        L += ["## Impatto della normalizzazione", "",
              "| Metrica | Raw | Normalizzato | Δ |", "|---|---|---|---|"]
        raw, cln = variants["raw"], variants["cleaned"]
        for k in ("macro_f1", "micro_f1", "precision", "recall", "exact_match", "parse_rate"):
            L.append(f"| {k} | {raw[k]:.4f} | {cln[k]:.4f} | {cln[k] - raw[k]:+.4f} |")
        L.append("")

    stages = summary.get("stage_contributions")
    if stages:
        L += [
            "### Da dove viene quel guadagno",
            "",
            "Il normalizzatore riscrive, non interpreta — se non dove indicato. Riattivando gli",
            "stadi uno alla volta si distingue cio' che il modello aveva gia' espresso da cio' che",
            "il parser deduce. La prima riga e' l'output grezzo; le successive sono cumulative.",
            "",
            "| Stadio | Macro F1 | Δ | Quota del guadagno | Conformi |",
            "|---|---|---|---|---|",
        ]
        for r in stages:
            d = "—" if r["delta_macro_f1"] is None else f"{r['delta_macro_f1']:+.4f}"
            q = "—" if r.get("share_of_gain") is None else f"{r['share_of_gain']:.1%}"
            L.append(f"| {r['stage']} | {r['macro_f1']:.4f} | {d} | {q} | {r['parse_rate']:.1%} |")
        L += ["", "Cosa fa ciascuno stadio:", ""]
        L += [f"- **{r['stage']}** — {r['description']}" for r in stages]
        pure = next((r for r in stages if r["stage"].startswith("riscrittura")), None)
        if pure and pure.get("share_of_gain") is not None:
            L += ["",
                  f"La riscrittura del formato, da sola, vale il **{pure['share_of_gain']:.0%}** del",
                  "guadagno totale, ed e' una trasformazione biiettiva: sottoclasse, simbolo,",
                  "iniziatore e destinatario erano gia' tutti nell'output del modello. Anche la",
                  "ricomposizione non introduce scelte, perche' la grammatica ammette una sola",
                  "lettura valida delle voci adiacenti. L'unico stadio che compie davvero una",
                  "scelta e' il troncamento dei codici a cinque caratteri, dentro *riparazioni*.",
                  ""]

    ci = summary.get("confidence_intervals") or {}
    cic = ci.get("per_category", {})
    L += ["## Per categoria", "",
          "| Categoria | F1 | IC 95% | Precision | Recall | Support | Strutturale | Relaxed |",
          "|---|---|---|---|---|---|---|---|"]
    for c in CATEGORIES:
        m = summary["per_category"].get(c)
        if not m:
            continue
        st = summary["structural"].get(c, {}).get("macro_f1")
        b = cic.get(c)
        span = f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]" if b else "—"
        L.append(f"| **{c.upper()}** | {m['f1']:.4f} | {span} | {m['precision']:.4f} "
                 f"| {m['recall']:.4f} | {m['support']} | {_fmt(st)} | {m['relaxed_f1']:.4f} |")
    L.append("")
    if cic:
        widest = max(cic.items(), key=lambda kv: kv[1]["ci_width"])
        L += [f"L'intervallo piu' ampio e' **{widest[0].upper()}**, {widest[1]['ci_width']:.3f} "
              "punti: su una categoria cosi' rara un confronto fra modelli e' informativo solo "
              "se il divario supera quell'ampiezza.", ""]

    L += ["## Sub-metriche strutturali", "",
          "Ogni componente del codice valutato separatamente. Per CHAR e le interazioni "
          "l'exact match sottostima sistematicamente le prestazioni.", ""]
    for c, comps in summary["structural"].items():
        parts = [f"{k} {comps[k]['f1']:.3f}" for k in COMPONENTS[c] if k in comps]
        L.append(f"- **{c.upper()}** (macro {comps['macro_f1']:.4f}): " + " · ".join(parts))
    L.append("")

    L += ["## Per collection", "", "| Collection | N | Macro F1 | Micro F1 | Exact |", "|---|---|---|---|---|"]
    for k, v in summary["by_collection"].items():
        L.append(f"| {k} | {v['n_dreams']} | {v['macro_f1']:.4f} | {v['micro_f1']:.4f} | {v['exact_match']:.4f} |")
    L += ["", "## Per scope di annotazione", "", "| Scope | N | Macro F1 | Micro F1 |", "|---|---|---|---|"]
    for k, v in summary["by_scope"].items():
        L.append(f"| {k} | {v['n_dreams']} | {v['macro_f1']:.4f} | {v['micro_f1']:.4f} |")

    cov = summary["coverage"]
    L += ["", "## Copertura", "",
          f"- Sogni gold: {cov['gold_dreams']} · predizioni: {cov['predicted_dreams']}",
          f"- Sogni gold senza predizione: **{cov['missing_predictions']}**",
          f"- Predizioni con `dream_id` inesistente: **{len(cov['unknown_dream_ids'])}**"
          + (f" — {', '.join(cov['unknown_dream_ids'][:12])}" if cov["unknown_dream_ids"] else "")]
    if summary.get("unparsable_predictions"):
        L += ["", "Codici non conformi alla grammatica, per categoria:", "",
              "```", json.dumps(summary["unparsable_predictions"], indent=2), "```"]

    model_report(model).write_text("\n".join(L) + "\n", encoding="utf-8")


def run(model: str, variants: dict | None = None, escludi=(), **extra) -> dict:
    """Valuta un modello e scrive i tre output.

    `extra` finisce tal quale in metrics_summary.json: serve per le sezioni
    specifiche di un modello, come la scomposizione del normalizzatore della
    baseline.

    `escludi`: sogni tolti da gold e predizioni insieme, e dichiarati nel
    riepilogo. Togliendoli dal solo gold, le loro predizioni passerebbero per
    identificativi inventati.
    """
    ensure_dirs()
    escludi = set(escludi)
    gold, pred = load_gold(), load_predictions(model)
    merged, coverage = align(gold[~gold.dream_id.isin(escludi)],
                             pred[~pred.dream_id.isin(escludi)])
    if escludi:
        extra = {**extra, "excluded_dreams": sorted(escludi)}
    slices = evaluate_model(merged)
    cis = confidence_intervals(merged)
    summary = build_summary(model, slices, coverage, confidence_intervals=cis,
                            **({"normalization_impact": variants} if variants else {}),
                            **extra)

    model_metrics_summary(model).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    per_dream_table(merged).to_csv(model_metrics_per_dream(model), index=False)
    write_report(model, summary, slices["overall"], variants)
    return summary
