"""Il report del TAPT (Sessione 12): `python run.py tapt report`.

Legge solo cio' che i run hanno lasciato in `results/tapt/` -- `perplexity.json`
e la storia di ogni modello, con la perdita sogno per sogno -- quindi gira
ovunque, senza GPU ne' modelli. I numeri si rigenerano da li', non si copiano.

Oltre alle curve, la diagnosi della risalita dopo il minimo ([F22]): se
riguarda quasi tutti i sogni e tutte le collection, e non dipende da quanto
ogni collection pesa nel train, e' overfitting del modello e non uno squilibrio
dei dati.
"""

import json

from hvdc.paths import RESULTS_TAPT, SILVER_CLEAN_CSV, TAPT_PERPLEXITY, TAPT_REPORT
from hvdc.tapt.train import LR, LR_GRIGLIA

MODELLI = ("gemma3", "gemma4", "t5gemma2")


def percorso_storia(chiave, lr):
    from hvdc.tapt.train import nome_lr

    return RESULTS_TAPT / f"storia_{chiave}_{nome_lr(lr)}.json"


def carica_storie(chiave):
    """{learning rate: storia} dei punti della griglia gia' girati."""
    return {lr: json.loads(percorso_storia(chiave, lr).read_text(encoding="utf-8"))
            for lr in LR_GRIGLIA if percorso_storia(chiave, lr).exists()}


def etichetta(lr, epoca):
    """Il nome di un candidato quando si sceglie fra piu' learning rate."""
    from hvdc.tapt.train import nome_lr

    return f"{nome_lr(lr)[2:]}@{epoca:g}"


def per_sogno(storia):
    """La storia di `addestra` come tabella lunga: epoca, sogno, nll, token."""
    import pandas as pd

    righe = [(v["epoca"], s, nll, tok)
             for v in storia for s, (nll, tok) in v["holdout"]["per_sogno"].items()]
    return pd.DataFrame(righe, columns=["epoca", "sogno", "nll", "token"])


def diagnosi(storia, migliore, collection, n_train, min_holdout=10):
    """Dove risale la perplessita' fra l'epoca scelta e l'ultima.

    `collection`: sogno -> collection; `n_train`: collection -> sogni nel train.
    La risalita e' sulla perdita per token, sogno per sogno.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    t = per_sogno(storia)
    ultima = max(v["epoca"] for v in storia)
    nll = t.pivot(index="sogno", columns="epoca", values="nll")
    tok = t.groupby("sogno").token.first()
    salita = (nll[ultima] - nll[migliore]) / tok
    # solo i peggioramenti: con una risalita netta piccola, i sogni che
    # migliorano la compensano e la quota del 10 % peggiore superava il 100 %
    cont = (nll[ultima] - nll[migliore]).clip(lower=0).sort_values(ascending=False)

    col = nll.index.map(collection)
    g = nll.groupby(col).sum()
    gt = tok.groupby(col).sum()
    ppl = np.exp(g.div(gt, axis=0))
    candidate = [e for e in nll.columns if e != 0]
    per_coll = pd.DataFrame({
        "n_holdout": tok.groupby(col).size(),
        "n_train": pd.Series(n_train).reindex(ppl.index),
        "minimo": ppl[candidate].idxmin(axis=1),
        "risalita": (ppl[ultima] / ppl[migliore] - 1) * 100,
    })
    abbastanza = per_coll[per_coll.n_holdout >= min_holdout]
    rho, p = spearmanr(abbastanza.n_train, abbastanza.risalita)

    quartile = pd.qcut(tok, 4, labels=["1 (corti)", "2", "3", "4 (lunghi)"])
    per_lunghezza = {}
    for q, idx in tok.groupby(quartile, observed=True).groups.items():
        dopo = np.exp(nll.loc[idx, ultima].sum() / tok[idx].sum())
        prima = np.exp(nll.loc[idx, migliore].sum() / tok[idx].sum())
        per_lunghezza[q] = (dopo / prima - 1) * 100

    return {
        "ultima": ultima,
        "sogni": len(nll),
        "quota_peggiorati": float((salita > 0).mean()),
        "quota_dal_10_peggiore": float(cont.head(len(cont) // 10).sum() / cont.sum()),
        "minimi": per_coll.minimo.value_counts().sort_index().to_dict(),
        "collection": len(per_coll),
        "rho": float(rho), "p": float(p), "n_rho": len(abbastanza),
        "per_lunghezza": per_lunghezza,
    }


def _lr(lr):
    """2e-4, non 0.0002: la griglia si legge per potenze."""
    from hvdc.tapt.train import nome_lr

    return nome_lr(lr)[2:].replace("e-0", "e-")


def _e(e):
    return f"{e:g}".replace(".", ",")


def _pct(x):
    return f"{x * 100:+.1f} %".replace(".", ",")


def _quota(x, decimali=1):
    return f"{x * 100:.{decimali}f} %".replace(".", ",")


def _n(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def scrivi(risultati, storie, diagnosi_per_modello):
    righe = [
        "# TAPT — pre-training adattivo sul silver (Sessione 12)",
        "",
        "Generato da `python run.py tapt report` a partire da `results/tapt/`. "
        "Non modificare a mano.",
        "",
        "Perplessita' sull'hold-out del silver (880 sogni, il 5 %, stratificato per "
        "collection e mai visto in addestramento). Ogni modello sul **proprio "
        "obiettivo**: causale per i due Gemma, span corruption (solo testo nascosto) "
        "per T5Gemma 2. **Le perplessita' del T5 non si confrontano con quelle dei "
        "Gemma**, e il suo delta non misura l'adattamento ai sogni: le sentinelle sono "
        "token mai addestrati, quindi il \"prima\" e' un modello che non conosce ancora "
        "il formato ([F20](../docs/findings.md)). Se il TAPT ha aiutato T5Gemma 2 lo dice "
        "l'ablazione della Sessione 14.",
        "",
        "## Sintesi",
        "",
        "| modello | obiettivo | prima | learning rate | epoca | dopo | delta | IC 95 % | scelta stabile | scheda |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in MODELLI:
        if k not in risultati:
            continue
        r = risultati[k]
        d = r["delta"]
        lr = r.get("lr", LR)
        f = d["frequenza_scelta"]
        # prima della griglia le chiavi erano le sole epoche
        freq = f.get(etichetta(lr, r["epoca_migliore"]),
                     f.get(f"{r['epoca_migliore']:g}", f.get(r["epoca_migliore"])))
        righe.append(
            f"| {k} | {r['obiettivo']} | {_n(r['prima']['perplessita'], 2)} | "
            f"{_lr(lr)} | {_e(r['epoca_migliore'])} | {_n(r['dopo']['perplessita'], 2)} | "
            f"{_pct(d['delta_relativo'])} | [{_pct(d['ic_basso'])}, {_pct(d['ic_alto'])}] | "
            f"{_quota(freq)} | {r['scheda']} |")
    righe += [
        "",
        "*Scelta stabile*: in quale quota dei 1.000 ricampionamenti bootstrap viene "
        "scelto lo stesso candidato (learning rate ed epoca). L'intervallo rifa' la "
        "scelta in ogni ricampionamento, quindi contiene anche l'ottimismo di aver "
        "scelto il migliore sullo stesso hold-out. Precisione NF4 con compute "
        "bfloat16, finestra 1.024 token, seme 42, LoRA r 16 / alpha 32 sul solo ramo "
        "linguistico, learning rate costante nell'addestramento. Griglia dei learning "
        f"rate, uguale per i tre: {', '.join(_lr(x) for x in LR_GRIGLIA)}.",
        "",
        "## Curve",
        "",
        "Perplessita' sull'hold-out per learning rate; in grassetto il candidato "
        "scelto. Le epoche 0,25 / 0,5 / 0,75 sono misure dentro la prima epoca, "
        "candidate come le epoche intere. La perdita e' quella di addestramento del "
        "learning rate scelto, media sull'epoca (o sulla parte gia' fatta).",
        "",
    ]
    for k in MODELLI:
        if k not in storie:
            continue
        lr_scelto = risultati[k].get("lr", LR)
        migliore = risultati[k]["epoca_migliore"]
        lrs = sorted(storie[k], reverse=True)
        per_lr = {lr: {v["epoca"]: v for v in storie[k][lr]} for lr in lrs}
        epoche = sorted({e for d in per_lr.values() for e in d})
        righe += [f"### {k}", "",
                  "| epoca | " + " | ".join(f"lr {_lr(lr)}" for lr in lrs)
                  + " | perdita train (lr scelto) |",
                  "|---|" + "---|" * len(lrs) + "---|"]
        for e in epoche:
            celle = []
            for lr in lrs:
                v = per_lr[lr].get(e)
                c = "—" if v is None else _n(v["holdout"]["perplessita"])
                if v is not None and lr == lr_scelto and e == migliore:
                    c = f"**{c}**"
                celle.append(c)
            v = per_lr[lr_scelto].get(e)
            perdita = "—" if v is None or v["perdita"] is None else _n(v["perdita"], 4)
            righe.append(f"| {_e(e)} | " + " | ".join(celle) + f" | {perdita} |")
        intere = [v["secondi"] for v in storie[k][lr_scelto]
                  if v["epoca"] and float(v["epoca"]).is_integer()]
        if intere:
            righe += ["", f"Circa {sum(intere) / len(intere) / 60:.0f} minuti per epoca "
                      f"su {risultati[k]['scheda']}."]
        righe.append("")

    righe += [
        "## Dove risale la perplessita' dopo il minimo",
        "",
        "Nel run del learning rate scelto, fra l'epoca scelta e l'ultima, sogno per "
        "sogno e collection per collection. "
        "Se la risalita fosse dovuta ai dati -- un sognatore molto rappresentato "
        "imparato a memoria -- sarebbe concentrata su poche collection e crescerebbe "
        "con il loro peso nel train ([F22](../docs/findings.md)).",
        "",
        "| modello | sogni peggiorati | quota dei peggioramenti dal 10 % dei sogni peggiori | "
        "collection col minimo all'epoca... | Spearman peso nel train / risalita | "
        "risalita per quartile di lunghezza (corti → lunghi) |",
        "|---|---|---|---|---|---|",
    ]
    for k in MODELLI:
        if k not in diagnosi_per_modello:
            continue
        dg = diagnosi_per_modello[k]
        if dg is None:
            righe.append(f"| {k} | minimo all'ultima epoca del run: nessuna risalita "
                         "| — | — | — | — |")
            continue
        minimi = ", ".join(f"{_e(e)}: {n}" for e, n in dg["minimi"].items())
        lung = " / ".join(f"{v:+.0f} %" for v in dg["per_lunghezza"].values())
        righe.append(
            f"| {k} | {_quota(dg['quota_peggiorati'])} | "
            f"{_quota(dg['quota_dal_10_peggiore'], 0)} | "
            f"{minimi} (di {dg['collection']}) | ρ = {_n(dg['rho'], 2)}, "
            f"p = {_n(dg['p'], 2)} ({dg['n_rho']} collection) | {lung} |")
    righe += [
        "",
        "Spearman sulle sole collection con almeno 10 sogni nell'hold-out: sotto, la "
        "perplessita' di una collection e' troppo rumorosa per essere letta.",
        "",
    ]
    TAPT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    TAPT_REPORT.write_text("\n".join(righe), encoding="utf-8")
    return TAPT_REPORT


def main():
    import pandas as pd

    from hvdc.tapt import holdout as H

    if not TAPT_PERPLEXITY.exists():
        raise SystemExit(f"{TAPT_PERPLEXITY} assente: il TAPT non ha ancora girato")
    risultati = json.loads(TAPT_PERPLEXITY.read_text(encoding="utf-8"))
    silver = pd.read_csv(SILVER_CLEAN_CSV).set_index("dream_id")
    collection = silver.collection_name.to_dict()
    n_train = silver.loc[H.carica("train")].collection_name.value_counts().to_dict()

    storie, diagnosi_per_modello = {}, {}
    for k in MODELLI:
        s = carica_storie(k)
        lr = risultati.get(k, {}).get("lr", LR)
        if k not in risultati or lr not in s:
            continue
        storie[k] = s
        ultima = max(v["epoca"] for v in s[lr])
        # col minimo all'ultima epoca non c'e' risalita da diagnosticare
        diagnosi_per_modello[k] = (
            None if risultati[k]["epoca_migliore"] == ultima
            else diagnosi(s[lr], risultati[k]["epoca_migliore"], collection, n_train))
    print(f"report in {scrivi(risultati, storie, diagnosi_per_modello)}")


if __name__ == "__main__":
    main()
