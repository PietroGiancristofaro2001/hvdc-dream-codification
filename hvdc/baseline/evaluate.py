"""Valutazione della baseline Claude few-shot.

Oltre al report standard prodotto da `hvdc.eval.report`, misura due cose
specifiche di questa baseline.

**Impatto della normalizzazione**: le stesse metriche sugli output grezzi e su
quelli normalizzati. La differenza e' il risultato diagnostico centrale — quanta
parte dell'errore apparente e' sintassi e non comprensione.

**Contributo di ciascuno stadio del normalizzatore**: quel guadagno viene dal
modello o dal parser? La domanda e' legittima e va anticipata. Riattivando gli
stadi uno alla volta si vede quanto proviene da riscrittura biiettiva del formato
— che non aggiunge nulla, quindi il modello quel codice lo sapeva — e quanto da
inferenze del parser.
"""

from __future__ import annotations

import json

import pandas as pd

from hvdc.baseline.format import Stages, load_batches, normalize_codes
from hvdc.config import CATEGORIES
from hvdc.eval import report
from hvdc.eval.metrics import Evaluation
from hvdc.paths import ROOT, ensure_dirs

#: solo gli identificativi: gli esempi completi contengono il testo dei sogni, che non si ridistribuisce
FEWSHOT_IDS = ROOT / "skills" / "fewshot_ids.txt"

MODEL = "baseline"

#: gli stadi del normalizzatore, in ordine di quanta interpretazione richiedono.
#: Ognuno aggiunge il precedente, cosi' i delta si leggono come contributi.
STAGE_LADDER = [
    ("grezzo",
     None,
     "output di Claude senza alcuna conversione"),
    ("riscrittura del formato",
     Stages(stray_d=False, repair=False, defragment=False),
     "spazi, separatori, riordino dei campi, prefissi: biiettiva, non aggiunge informazione"),
    ("+ D spuria",
     Stages(repair=False, defragment=False),
     "scarta la D costante nel campo centrale, verificata indipendente dai partecipanti"),
    ("+ riparazioni",
     Stages(defragment=False),
     "omoglifi cirillici e troncamento a 4 caratteri quando i primi 4 sono validi"),
    ("+ ricomposizione",
     Stages(),
     "unisce voci adiacenti quando la grammatica ammette una sola lettura"),
]


def _raw_predictions() -> pd.DataFrame:
    """Le predizioni cosi' come Claude le ha emesse, senza alcuna conversione."""
    rows = []
    for d in load_batches()[0]:
        codes = d.get("codes") or {}
        row = {"dream_id": d["dream_id"]}
        row.update({c: json.dumps([str(x) for x in (codes.get(c) or [])]) for c in CATEGORIES})
        rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(subset=["dream_id"], keep="last")


def _predictions_with(stages: Stages) -> pd.DataFrame:
    rows = []
    for d in load_batches()[0]:
        norm, _, _ = normalize_codes(d.get("codes") or {}, stages)
        rows.append({"dream_id": d["dream_id"], **{c: json.dumps(norm[c]) for c in CATEGORIES}})
    return pd.DataFrame(rows).drop_duplicates(subset=["dream_id"], keep="last")


def _headline(ev: Evaluation) -> dict:
    o = ev.as_dict()["overall"]
    return {k: o[k] for k in ("macro_f1", "micro_f1", "precision", "recall", "exact_match", "parse_rate")}


def _score(gold: pd.DataFrame, pred: pd.DataFrame, relaxed: bool = False) -> Evaluation:
    merged, _ = report.align(gold, report._parse_lists(pred))
    return report.evaluate_model(merged, compute_relaxed=relaxed)["overall"]


def normalization_impact(gold: pd.DataFrame) -> dict:
    """Metriche prima e dopo la normalizzazione completa."""
    return {
        "raw": _headline(_score(gold, _raw_predictions())),
        "cleaned": _headline(_score(gold, report.load_predictions(MODEL))),
    }


def stage_contributions(gold: pd.DataFrame) -> list[dict]:
    """Quanto ciascuno stadio del normalizzatore aggiunge alla Macro F1."""
    out, prev = [], None
    for name, stages, why in STAGE_LADDER:
        pred = _raw_predictions() if stages is None else _predictions_with(stages)
        ev = _score(gold, pred)
        m = ev.macro_f1
        out.append({
            "stage": name,
            "description": why,
            "macro_f1": round(m, 6),
            "micro_f1": round(ev.overall.f1, 6),
            "parse_rate": round(ev.parse_rate, 6),
            "delta_macro_f1": None if prev is None else round(m - prev, 6),
        })
        prev = m
    total = out[-1]["macro_f1"] - out[0]["macro_f1"]
    for r in out[1:]:
        r["share_of_gain"] = round(r["delta_macro_f1"] / total, 4) if total else None
    return out


def fewshot_ids() -> set[str]:
    """I sogni che la skill mostra come esempi, con la loro codifica gold.

    Si tolgono da ogni valutazione della baseline: li ha visti risolti nel
    prompt, e contarli le regalerebbe punti. Due dei tre stanno in dev e test,
    quindi lo stesso vale per ogni confronto con la baseline su quei fold.
    """
    righe = FEWSHOT_IDS.read_text(encoding="utf-8").splitlines()
    return {r.strip() for r in righe if r.strip() and not r.startswith("#")}


def main():
    ensure_dirs()
    print("Valutazione baseline...")
    esclusi = fewshot_ids()
    gold = report.load_gold()
    gold = gold[~gold.dream_id.isin(esclusi)]
    print(f"  esclusi i {len(esclusi)} sogni few-shot della skill")
    variants = normalization_impact(gold)
    print("  scomposizione degli stadi del normalizzatore...")
    stages = stage_contributions(gold)

    summary = report.run(MODEL, variants=variants, escludi=esclusi,
                         stage_contributions=stages)

    o, cov = summary["overall"], summary["coverage"]
    print(f"  sogni valutati      : {summary['n_dreams']}")
    print(f"  Macro F1 (corpus)   : {o['macro_f1']:.4f}")
    print(f"  Micro F1            : {o['micro_f1']:.4f}")
    print(f"  Exact match         : {o['exact_match']:.4f}")
    print(f"  HCS                 : {o['hcs']:.4f}")
    print(f"  codici conformi     : {o['parse_rate']:.1%}")
    print(f"  Macro F1 raw -> norm: {variants['raw']['macro_f1']:.4f} -> {variants['cleaned']['macro_f1']:.4f}")
    pure = next((r for r in stages if r["stage"] == "riscrittura del formato"), None)
    if pure and pure.get("share_of_gain") is not None:
        print(f"  di cui pura riscrittura del formato: {pure['share_of_gain']:.0%}")
    if cov["unknown_dream_ids"]:
        print(f"  ATTENZIONE: {len(cov['unknown_dream_ids'])} predizioni con dream_id inesistente "
              f"({', '.join(cov['unknown_dream_ids'][:3])}...)")
    print("Completato.")


if __name__ == "__main__":
    main()
