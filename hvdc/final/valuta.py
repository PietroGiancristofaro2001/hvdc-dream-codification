"""La valutazione finale (Sessione 18): tabella, confronti, scomposizioni, grafici.

    python run.py final dev        # la prova, sul dev
    python run.py final test       # la Sessione 18, solo con SBLOCCA_TEST

Legge solo le predizioni salvate (`hvdc.final.sistemi`), quindi gira senza GPU.

**L'insieme di confronto** e' il fold meno i sogni few-shot della baseline, lo
stesso per tutti i sistemi, come nel report del dev.

**Due incertezze, tenute distinte.** La deviazione standard fra i cinque semi
misura quanto cambia riaddestrando; l'intervallo bootstrap ricampiona i sogni,
gli stessi per ogni seme e per i due sistemi di un confronto, e dice quanto il
numero dipende da quali sogni capitano. Il punteggio di un sistema e' la media
dei semi, mai il seme migliore.

**Il sistema di RQ1 si sceglie sul dev**, anche quando si valuta il test: la
pipeline completa (v1 col TAPT o v2) con la Macro F1 media piu' alta sul dev. Sceglierlo sul test vorrebbe
dire usare il test per decidere che cosa misurare sul test.

Le categorie rare sono esplorative: con una ventina di positivi la differenza
minima rilevabile e' intorno a 0,30.
"""

import csv
import json
import statistics

import numpy as np

from hvdc.config import CATEGORIES
from hvdc.final import SBLOCCA_TEST, SPLITS
from hvdc.final import sistemi as S
from hvdc.paths import REPORTS

#: 10.000 dal 2026-11-01, prima del test (preregistrazione-v2): con 1.000 il p vicino
#: alla soglia piu' severa di Holm, 0,0125, ha un errore Monte Carlo di circa 0,0035
N_BOOT = 10_000
#: la collezione di un sognatore solo, con una convenzione sola (F1): RQ1 senza di lui e'
#: esplorativo, accanto a quella dichiarata
ED = "Ed: dreams of his late wife"
RARE = ("sex", "succ", "gf", "fail")
#: entro questa distanza sul dev due sistemi per RQ1 sono pari: la soglia della griglia
PARI = 0.01
#: l'accordo perfetto fra codificatori umani nello studio su Barb Sanders (Domhoff,
#: tabella 2): il riferimento della metrica di accordo. Sfortuna e buona sorte vi
#: sono insieme, successo e fallimento insieme come striving
ACCORDO_UMANI = {"char": .92, "agg": .92, "fri": .84, "sex": 1.00, "mf": .88, "gf": .88,
                 "succ": .78, "fail": .78, "emot": .88}
#: l'ordine fisso dei colori (palette di riferimento, validata): l'entita', non il rango
COLORI = {"baseline": "#2a78d6", "gemma3": "#eb6834", "t5gemma2": "#1baf7a", "gemma4": "#eda100"}


# --- dati ---------------------------------------------------------------------

def gold_fold(fold):
    from hvdc.data.split import load_split
    from hvdc.eval.report import load_gold

    ids = set(load_split(fold, unlock_test=SBLOCCA_TEST) if fold == "test" else load_split(fold))
    g = load_gold()
    return g[g.dream_id.isin(ids)].set_index("dream_id")


def insieme_confronto(gold):
    from hvdc.baseline.evaluate import fewshot_ids

    esclusi = fewshot_ids() & set(gold.index)
    return sorted(set(gold.index) - esclusi), sorted(esclusi)


def matrice(pred, gold, ids):
    """(sogni, 13, 3): tp, fp, fn per categoria. Un sogno senza predizione conta
    tutto il suo gold come mancato, come nella baseline: toglierlo dal
    denominatore farebbe salire il punteggio per il motivo sbagliato."""
    from hvdc.eval.metrics import dream_counts

    M = np.zeros((len(ids), len(CATEGORIES), 3), dtype=np.int64)
    for i, d in enumerate(ids):
        c = dream_counts({x: gold.at[d, x] for x in CATEGORIES}, pred.get(d) or {},
                         bool(gold.at[d, "is_9_category_only"]))
        for cat, v in c["cats"].items():
            M[i, CATEGORIES.index(cat)] = v
    return M


def macro_f1(somme):
    """Macro F1 corpus-level da somme (..., 13, 3), sulle categorie con almeno un
    codice gold o predetto: la stessa definizione di `hvdc.eval.metrics.aggregate`."""
    tp, fp, fn = somme[..., 0], somme[..., 1], somme[..., 2]
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    presenti = (tp + fp + fn) > 0
    return (f1 * presenti).sum(-1) / np.maximum(presenti.sum(-1), 1)


def f1_categorie(somme):
    tp, fp, fn = somme[..., 0], somme[..., 1], somme[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan)


def pesi_bootstrap(n, b=N_BOOT, seed=0):
    """(b, n): quante volte ogni sogno entra in ogni ricampionamento. Gli stessi
    per tutti i sistemi: e' cio' che rende i confronti appaiati."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=b)


def distribuzione(semi_m, W):
    """La Macro F1 media dei semi in ogni ricampionamento. `semi_m`: (semi, sogni, 13, 3)."""
    s, d = semi_m.shape[:2]
    somme = np.einsum("bd,sdk->bsk", W, semi_m.reshape(s, d, -1)).reshape(len(W), s, len(CATEGORIES), 3)
    return macro_f1(somme).mean(axis=1)


def intervallo(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


# --- sistemi ----------------------------------------------------------------

def carica_sistemi(fold, gold, ids):
    """{sistema: (semi, sogni, 13, 3)} per i sistemi con predizioni, baseline compresa."""
    from hvdc.eval.report import load_predictions

    out = {}
    base = load_predictions("baseline").set_index("dream_id")
    pred_b = {d: {c: base.at[d, c] for c in CATEGORIES} for d in ids if d in base.index}
    out[S.BASELINE] = matrice(pred_b, gold, ids)[None]
    for sistema, file in S.disponibili(fold).items():
        out[sistema] = np.stack([matrice(S.carica(f), gold, ids) for f in file.values()])
    return out


def punteggi(m):
    per_seme = macro_f1(m.sum(axis=1))
    return {"media": float(per_seme.mean()), "per_seme": per_seme.tolist(),
            "sd": float(np.std(per_seme, ddof=1)) if len(per_seme) > 1 else None}


def sistema_rq1():
    """Il fine-tunato con la Macro F1 media piu' alta sul dev: si sceglie li'.

    Fra le pipeline complete soltanto, v1 col TAPT e v2. Le versioni senza TAPT sono
    ablazioni, esistono per misurare un componente; e spesso hanno un seme solo,
    e il massimo fra sistemi con numeri di semi diversi favorisce chi ne ha meno,
    perche' un seme solo ha piu' varianza da cui pescare."""
    gold = gold_fold("dev")
    ids, _ = insieme_confronto(gold)
    sis = {k: v for k, v in carica_sistemi("dev", gold, ids).items()
           if k != S.BASELINE and not k.endswith("_base")}
    return max(sis, key=lambda k: punteggi(sis[k])["media"]) if sis else None


def pari_rq1(rq1):
    """Le pipeline complete entro `PARI` dal sistema di RQ1 sul dev: si riportano
    anche loro sul test, con cio' che le distingue (deciso il 2026-10-31). La
    domanda dichiarata resta una, sul sistema scelto."""
    if rq1 is None:
        return []
    gold = gold_fold("dev")
    ids, _ = insieme_confronto(gold)
    sis = {k: punteggi(v)["media"] for k, v in carica_sistemi("dev", gold, ids).items()
           if k != S.BASELINE and not k.endswith("_base")}
    return sorted(k for k, v in sis.items() if k != rq1 and sis[rq1] - v < PARI)


def p_bilaterale(d):
    """p bootstrap a due code per Δ = 0, con la correzione +1 che impedisce p = 0
    con un numero finito di ricampionamenti."""
    b = len(d)
    coda = min((d <= 0).sum(), (d >= 0).sum())
    return min(1.0, 2 * (coda + 1) / (b + 1))


def holm(p):
    """p corretti con Holm (1979), nell'ordine dato."""
    ordine = sorted(range(len(p)), key=lambda i: p[i])
    out, corrente = [0.0] * len(p), 0.0
    for r, i in enumerate(ordine):
        corrente = max(corrente, min(1.0, (len(p) - r) * p[i]))
        out[i] = corrente
    return out


def domande_dichiarate(sistemi, dist, p, rq1):
    """Le domande pre-registrate: RQ1, RQ2, TAPT e self-training dal 2026-10-31, il
    TAPT dopo il self-training dal 2026-11-03 (preregistrazione-v3). Quelle sui modelli
    sono un test ciascuna, sulla media dei Δ dei modelli disponibili, cosi' le domande
    restano cinque e non tredici."""
    def coppie(pairs):
        pairs = [(a, b) for a, b in pairs if a in sistemi and b in sistemi]
        if not pairs:
            return None
        d = np.mean([dist[a] - dist[b] for a, b in pairs], axis=0)
        delta = float(np.mean([p[a]["media"] - p[b]["media"] for a, b in pairs]))
        return delta, d, len(pairs), sd_delta(p, pairs)

    q = [("RQ1: migliore fine-tunato − baseline", coppie([(rq1, S.BASELINE)] if rq1 else [])),
         ("RQ2: T5Gemma 2 − Gemma 3 (v1)", coppie([("t5gemma2_v1_tapt", "gemma3_v1_tapt")])),
         ("TAPT: v1 − v1 senza TAPT, media dei modelli",
          coppie([(f"{m}_v1_tapt", f"{m}_v1_base") for m in S.MODELLI])),
         ("self-training: v2 − v1, media dei modelli",
          coppie([(f"{m}_v2", f"{m}_v1_tapt") for m in S.MODELLI])),
         ("TAPT dopo il self-training: v2 − v2 senza TAPT, media dei modelli",
          coppie([(f"{m}_v2", f"{m}_v2_base") for m in S.MODELLI]))]
    q = [(e, x) for e, x in q if x is not None]
    pv = [p_bilaterale(x[1]) for _, x in q]
    return [(e, x[0], *intervallo(x[1]), x[2], pr, pa, x[3])
            for (e, x), pr, pa in zip(q, pv, holm(pv))]


def interazione(sistemi, dist, p):
    """TAPT x self-training, descrittiva (deciso il 2026-11-03): il guadagno del TAPT con
    il self-training meno quello senza, media dei modelli. E' per costruzione la differenza
    fra due domande dichiarate, quindi un test suo conterebbe due volte gli stessi dati."""
    quattro = [(f"{m}_v2", f"{m}_v2_base", f"{m}_v1_tapt", f"{m}_v1_base") for m in S.MODELLI]
    quattro = [x for x in quattro if all(k in sistemi for k in x)]
    if not quattro:
        return []
    d = np.mean([(dist[a] - dist[b]) - (dist[c] - dist[e]) for a, b, c, e in quattro], axis=0)
    delta = float(np.mean([(p[a]["media"] - p[b]["media"]) - (p[c]["media"] - p[e]["media"])
                           for a, b, c, e in quattro]))
    lo, hi = intervallo(d)
    return ["", f"**Interazione TAPT × self-training** (descrittiva, senza test): "
            f"(v2 − v2 senza TAPT) − (v1 − v1 senza TAPT), media di {len(quattro)} modelli, "
            f"{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]. E' la differenza fra la quinta domanda e la "
            "terza: un test suo conterebbe due volte gli stessi dati."]


def sd_delta(p, pairs):
    """La deviazione standard fra semi del Δ, accanto all'intervallo sui sogni (deciso il
    2026-11-01): il seme i di A contro il seme i di B; la baseline, un seme solo, vale lo
    stesso per tutti i semi. Per piu' coppie, il Δ medio delle coppie seme per seme."""
    per_seme = []
    for a, b in pairs:
        sa, sb = np.asarray(p[a]["per_seme"]), np.asarray(p[b]["per_seme"])
        n = max(len(sa), len(sb))
        if len(sa) not in (1, n) or len(sb) not in (1, n):
            return None
        per_seme.append(np.resize(sa, n) - np.resize(sb, n))
    n = min(len(x) for x in per_seme)
    if n < 2:
        return None
    return float(np.std(np.mean([x[:n] for x in per_seme], axis=0), ddof=1))


def confronti(sistemi, rq1, pari=()):
    """(etichetta, A, B) dei confronti della tesi, fra quelli disponibili."""
    c = []
    if rq1:
        c.append(("RQ1: migliore fine-tunato − baseline", rq1, S.BASELINE))
    for k in pari:
        c.append((f"RQ1, pari sul dev: {k} − baseline", k, S.BASELINE))
        c.append((f"RQ1, pari sul dev: {rq1} − {k}", rq1, k))
    for m in S.MODELLI:
        c.append((f"{m} v1 − baseline", f"{m}_v1_tapt", S.BASELINE))
    c += [("RQ2: T5Gemma 2 − Gemma 3 (v1)", "t5gemma2_v1_tapt", "gemma3_v1_tapt"),
          ("RQ2: T5Gemma 2 − Gemma 3 (v2)", "t5gemma2_v2", "gemma3_v2"),
          ("Gemma 4 − T5Gemma 2 (v1)", "gemma4_v1_tapt", "t5gemma2_v1_tapt"),
          ("Gemma 4 − Gemma 3 (v1)", "gemma4_v1_tapt", "gemma3_v1_tapt")]
    for m in S.MODELLI:
        c.append((f"TAPT, {m}: v1 − v1 senza TAPT", f"{m}_v1_tapt", f"{m}_v1_base"))
    for m in S.MODELLI:
        c.append((f"self-training, {m}: v2 − v1", f"{m}_v2", f"{m}_v1_tapt"))
    # la quarta cella: il TAPT dopo il self-training, e il self-training senza TAPT
    for m in S.MODELLI:
        c.append((f"TAPT, {m}: v2 − v2 senza TAPT", f"{m}_v2", f"{m}_v2_base"))
    for m in S.MODELLI:
        c.append((f"self-training senza TAPT, {m}: v2 − v1", f"{m}_v2_base", f"{m}_v1_base"))
    return [(e, a, b) for e, a, b in c if a in sistemi and b in sistemi]


def senza_ed(gold, ids, sistemi, rq1, pari=()):
    """RQ1 senza la collezione Ed, esplorativo (deciso il 2026-11-01): quanto del vantaggio
    sulla baseline viene dalla sola convenzione di quel sognatore. RQ1 resta quella con Ed."""
    if not rq1 or S.BASELINE not in sistemi:
        return []
    tieni = np.array([gold.at[d, "collection_name"] != ED for d in ids])
    if tieni.all():
        return []
    W = pesi_bootstrap(int(tieni.sum()), seed=1)
    righe = ["", "### RQ1 senza Ed (esplorativo)", "",
             f"Lo stesso confronto sui {int(tieni.sum())} sogni fuori da `{ED}`: nessun test "
             "dichiarato, RQ1 resta quella sopra.", "",
             "| sistema | Δ Macro F1 contro la baseline, senza Ed | IC 95 % |", "|---|---|---|"]
    base = distribuzione(sistemi[S.BASELINE][:, tieni], W)
    for k in [rq1, *pari]:
        d = distribuzione(sistemi[k][:, tieni], W) - base
        delta = float(macro_f1(sistemi[k][:, tieni].sum(axis=1)).mean()
                      - macro_f1(sistemi[S.BASELINE][:, tieni].sum(axis=1)).mean())
        lo, hi = intervallo(d)
        righe.append(f"| {k} | {delta:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    return righe


# --- report -------------------------------------------------------------------

def _f(x, n=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def incompleti(sistemi):
    """I fine-tunati a cui mancano semi, o che mancano del tutto: sul test non si
    valuta finche' ce n'e' uno. Una media su quattro semi, o una domanda sulla media di
    due modelli invece di tre, e' proprio cio' che la regola dei semi esclude."""
    attesi = len(S.semi())
    return [f"{k}: {len(sistemi[k]) if k in sistemi else 0} semi su {attesi}"
            for k in S.tutti() if k not in sistemi or len(sistemi[k]) != attesi]


def esegui(fold):
    if fold not in SPLITS:
        raise ValueError(fold)
    gold = gold_fold(fold)
    ids, esclusi = insieme_confronto(gold)
    sistemi = carica_sistemi(fold, gold, ids)
    if fold == "test" and (manca := incompleti(sistemi)):
        raise SystemExit("predizioni del test incomplete, nessun numero:\n  " + "\n  ".join(manca))
    W = pesi_bootstrap(len(ids))
    dist = {k: distribuzione(v, W) for k, v in sistemi.items()}
    p = {k: punteggi(v) for k, v in sistemi.items()}
    rq1 = sistema_rq1()
    pari = pari_rq1(rq1)

    cartella = S.FINALE / fold
    cartella.mkdir(parents=True, exist_ok=True)
    righe_tab = []
    for k, v in sistemi.items():
        lo, hi = intervallo(dist[k])
        righe_tab.append({"sistema": k, "semi": len(v), "macro_f1": p[k]["media"],
                          "sd_semi": p[k]["sd"], "ic_basso": lo, "ic_alto": hi})
    with (cartella / "tabella.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(righe_tab[0]))
        w.writeheader()
        w.writerows(righe_tab)

    L = [f"# Valutazione finale — {fold}", "",
         "Generato da `python run.py final " + fold + "`. Non modificare a mano.", "",
         f"Insieme di confronto: {len(ids)} sogni del {fold}, meno {len(esclusi)} few-shot della "
         f"baseline ({', '.join(esclusi) or 'nessuno'}). Decodifica libera per tutti. "
         "Macro F1 corpus-level: media dei semi, deviazione standard fra semi, intervallo "
         f"bootstrap al 95 % sui sogni ({N_BOOT} ricampionamenti, gli stessi per tutti).", ""]
    if fold == "dev":
        L += ["> **Prova della pipeline sul dev.** Il dev ha scelto configurazioni ed epoche: "
              "questi numeri sono ottimisti e non sono il risultato della tesi.", ""]
    L += ["## Tabella principale", "",
          "| sistema | semi | Macro F1 (media) | sd fra semi | IC 95 % sui sogni |", "|---|---|---|---|---|"]
    for r in sorted(righe_tab, key=lambda r: -r["macro_f1"]):
        L.append(f"| {r['sistema']} | {r['semi']} | {r['macro_f1']:.3f} | {_f(r['sd_semi'])} | "
                 f"[{r['ic_basso']:.3f}, {r['ic_alto']:.3f}] |")

    L += ["", "## Domande dichiarate", "",
          "Le cinque domande pre-registrate prima di aprire il test (le prime quattro il "
          "2026-10-31, la quinta il 2026-11-03): solo su queste la tesi conclude. p bootstrap a "
          "due code, corretti insieme con Holm; quelle sui modelli sono un test ciascuna sulla "
          "media dei Δ dei modelli disponibili. Tutti gli altri confronti sono "
          "**esplorativi**.", "",
          "| domanda | Δ Macro F1 | IC 95 % | sd fra semi | modelli | p | p Holm | a α = 0.05 |",
          "|---|---|---|---|---|---|---|---|"]
    for e, d, lo, hi, n, pr, pa, sd in domande_dichiarate(sistemi, dist, p, rq1):
        L.append(f"| {e} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {_f(sd)} | {n} | {pr:.4f} | "
                 f"{pa:.4f} | {'si' if pa < 0.05 else 'no'} |")
    L += interazione(sistemi, dist, p)
    L += senza_ed(gold, ids, sistemi, rq1, pari)

    L += ["", "## Confronti appaiati", "",
          f"Sistema di RQ1, scelto sul dev: **{rq1}**"
          + (f"; pari sul dev (entro {PARI}): {', '.join(pari)}, riportati anche loro" if pari else "")
          + ". Δ = A − B sulla media dei semi; intervallo sui sogni ricampionati insieme per A e B.", "",
          "| confronto | A | B | Δ Macro F1 | IC 95 % | P(Δ > 0) |", "|---|---|---|---|---|---|"]
    righe_conf = []
    for e, a, b in confronti(sistemi, rq1, pari):
        d = dist[a] - dist[b]
        lo, hi = intervallo(d)
        delta = p[a]["media"] - p[b]["media"]
        righe_conf.append((e, delta, lo, hi))
        L.append(f"| {e} | {a} | {b} | {delta:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {float((d > 0).mean()):.2f} |")

    principali = [k for k in [S.BASELINE] + [f"{m}_v1_tapt" for m in S.MODELLI]
                  + [f"{m}_v2" for m in S.MODELLI] if k in sistemi]
    positivi = {c: int(sistemi[S.BASELINE][0, :, i, [0, 2]].sum()) for i, c in enumerate(CATEGORIES)}
    f1c = {k: np.nanmean(f1_categorie(sistemi[k].sum(axis=1)), axis=0) for k in principali}
    L += ["", "## Per categoria", "",
          "F1 media dei semi. Le categorie marcate † sono rare: confronti **esplorativi**.", "",
          "| categoria | codici gold | " + " | ".join(principali) + " |",
          "|---|---|" + "---|" * len(principali)]
    for i, c in enumerate(CATEGORIES):
        L.append(f"| {c}{' †' if c in RARE else ''} | {positivi[c]} | "
                 + " | ".join(_f(float(f1c[k][i])) for k in principali) + " |")

    L += ["", "## Per collezione e per scope", "",
          "Macro F1 media dei semi sui sottoinsiemi. Collezioni con meno di 20 sogni nel fold: "
          "solo indicative.", "",
          "| sottoinsieme | sogni | " + " | ".join(principali) + " |",
          "|---|---|" + "---|" * len(principali)]
    gruppi = {f"collezione: {c}": [i for i, d in enumerate(ids) if gold.at[d, "collection_name"] == c]
              for c in sorted(gold.loc[ids, "collection_name"].unique())}
    gruppi["scope: 9 categorie"] = [i for i, d in enumerate(ids) if gold.at[d, "is_9_category_only"]]
    gruppi["scope: 13 categorie"] = [i for i, d in enumerate(ids) if not gold.at[d, "is_9_category_only"]]
    for g, idx in gruppi.items():
        if idx:
            L.append(f"| {g} | {len(idx)} | " + " | ".join(
                f"{float(macro_f1(sistemi[k][:, idx].sum(axis=1)).mean()):.3f}" for k in principali) + " |")

    L += ["", "## Struttura e coerenza", "",
          "Media dei semi. HCS: riferimenti a personaggi validi; codici conformi alla grammatica.", "",
          "| sistema | Micro F1 | exact match | HCS | sogni senza violazioni | codici conformi |",
          "|---|---|---|---|---|---|"]
    qual = {k: qualita(fold, k, gold, ids) for k in principali}
    for k in principali:
        v = qual[k]
        L.append(f"| {k} | " + " | ".join(_f(v[x]) for x in
                 ("micro_f1", "exact_match", "hcs", "hcs_clean_rate", "parse_rate")) + " |")

    L += sezione_vincolo(fold, gold, ids, sistemi, W)

    L += ["", "## Presenza per sogno", "",
          "La categoria c'e' o no nel sogno, nel gold e nella predizione: giusta anche quando il "
          "codice e' sbagliato. F1 di presenza, media dei semi; esplorativa.", "",
          "| categoria | " + " | ".join(principali) + " |", "|---|" + "---|" * len(principali)]
    for c in CATEGORIES:
        L.append(f"| {c}{' †' if c in RARE else ''} | "
                 + " | ".join(_f(qual[k]["presenza"].get(c)) for k in principali) + " |")
    L.append("| **media** | " + " | ".join(_f(qual[k]["presenza_macro"]) for k in principali) + " |")

    L += ["", "## Accordo perfetto", "",
          "La misura di affidabilita' di Hall e Van de Castle, TP / (TP + FP + FN), media dei "
          "semi; accanto, l'accordo fra codificatori umani nello studio su Barb Sanders. Gli umani "
          "sono confrontati fra loro, il modello con un gold di consenso: il confronto e' "
          "indicativo.", "",
          "| categoria | umani | " + " | ".join(principali) + " |", "|---|---|" + "---|" * len(principali)]
    acc = {k: accordo_categorie(sistemi[k]) for k in principali}
    for i, c in enumerate(CATEGORIES):
        L.append(f"| {c}{' †' if c in RARE else ''} | {_f(ACCORDO_UMANI.get(c), 2)} | "
                 + " | ".join(_f(float(acc[k][i])) for k in principali) + " |")

    L += sezione_indici(fold, gold, ids, principali, rq1)

    grafici(fold, righe_tab, righe_conf, principali, f1c)
    L += ["", f"![confronti](figures/final_{fold}_confronti.png)",
          "", f"![per categoria](figures/final_{fold}_categorie.png)", ""]
    destinazione = REPORTS / f"final_{fold}.md"
    destinazione.write_text("\n".join(L), encoding="utf-8")
    if fold == "test":
        (S.FINALE / "ablation_table.csv").write_bytes((cartella / "tabella.csv").read_bytes())
    return destinazione


def sezione_vincolo(fold, gold, ids, sistemi, W):
    """Vincolata contro libera: seme 42, v1 col TAPT e senza, gli stessi sogni e gli stessi
    ricampionamenti dei confronti. Esplorativo per la preregistrazione: sul test si genera
    libero perche' il vincolo abbassava la Macro F1 sul dev (F23); questo dice se lo fa
    ancora. Vuota se le predizioni vincolate del fold non ci sono."""
    from hvdc.config import SEED
    from hvdc.final.genera import percorso_vincolato

    righe = []
    for sistema in [S.nome(m, v) for m in S.MODELLI for v in ("v1_tapt", "v1_base")]:
        f = percorso_vincolato(fold, sistema, SEED)
        file = S.disponibili(fold).get(sistema, {})
        if not f.exists() or SEED not in file:
            continue
        libera_p, vinc_p = S.carica(file[SEED]), S.carica(f)
        libera = sistemi[sistema][list(file).index(SEED)]
        vinc = matrice(vinc_p, gold, ids)
        d = distribuzione(vinc[None], W) - distribuzione(libera[None], W)
        lo, hi = intervallo(d)
        nl, nv = (sum(p.get(x) is None for x in ids) for p in (libera_p, vinc_p))
        righe.append((sistema, float(macro_f1(libera.sum(0))), float(macro_f1(vinc.sum(0))),
                      lo, hi, float((d > 0).mean()), nl, nv))
    if not righe:
        return []
    L = ["", "## Vincolata contro libera", "",
         f"Esplorativo. Seme {SEED}, v1 col TAPT e senza; lo stesso checkpoint generato libero e "
         "con la grammatica dei codici (`hvdc/finetune/schema.py`). Δ = vincolata − libera, "
         f"intervallo sui {len(ids)} sogni ricampionati insieme. Il sistema di ogni domanda resta "
         "quello libero.", "",
         "| sistema | libera | vincolata | Δ Macro F1 | IC 95 % | P(Δ > 0) | non parsati libera | "
         "non parsati vincolata |", "|---|---|---|---|---|---|---|---|"]
    for s, ml, mv, lo, hi, pp, nl, nv in righe:
        L.append(f"| {s} | {ml:.3f} | {mv:.3f} | {mv - ml:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {pp:.2f} | "
                 f"{nl}/{len(ids)} | {nv}/{len(ids)} |")
    return L


def predizioni(fold, sistema, ids):
    """Le predizioni di un sistema, una per seme: `[{dream_id: {categoria: codici}}]`."""
    from hvdc.eval.report import load_predictions

    if sistema == S.BASELINE:
        base = load_predictions("baseline").set_index("dream_id")
        return [{d: {c: base.at[d, c] for c in CATEGORIES} for d in ids if d in base.index}]
    return [S.carica(f) for f in S.disponibili(fold)[sistema].values()]


def qualita(fold, sistema, gold, ids):
    """Micro F1, exact match, HCS, conformita' e presenza per sogno dal valutatore
    condiviso, media dei semi."""
    from hvdc.eval.metrics import evaluate

    misure, presenze = [], []
    for pred in predizioni(fold, sistema, ids):
        ev = evaluate(({c: gold.at[d, c] for c in CATEGORIES}, pred.get(d) or {},
                       bool(gold.at[d, "is_9_category_only"])) for d in ids)
        misure.append({"micro_f1": ev.overall.f1, "exact_match": ev.exact_match, "hcs": ev.hcs,
                       "hcs_clean_rate": ev.hcs_clean_rate, "parse_rate": ev.parse_rate,
                       "presenza_macro": ev.presence_macro_f1})
        presenze.append({c: m.f1 for c, m in ev.presence.items() if m.has_data})
    out = {k: statistics.mean(m[k] for m in misure) for k in misure[0]}
    out["presenza"] = {c: statistics.mean(p[c] for p in presenze if c in p)
                       for c in CATEGORIES if any(c in p for p in presenze)}
    return out


def accordo_categorie(m):
    """Accordo perfetto per categoria, TP / (TP + FP + FN), media dei semi. `m`:
    (semi, sogni, 13, 3)."""
    import warnings

    s = m.sum(axis=1)
    den = s[..., 0] + s[..., 1] + s[..., 2]
    with warnings.catch_warnings():
        # una categoria senza codici in nessun seme non ha accordo: NaN, non un avviso
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.where(den > 0, s[..., 0] / np.maximum(den, 1), np.nan), axis=0)


def sezione_indici(fold, gold, ids, principali, rq1=None):
    """Gli indici del sognatore dai codici gold e dai predetti, letti rispetto alle
    norme pubblicate del sesso del sognatore (`hvdc.eval.indici`)."""
    from hvdc.eval import indici as I

    gruppi = {s: [d for d in ids if gold.at[d, "collection_name"] == s] for s in I.SOGNATORI}
    gruppi = {s: v for s, v in gruppi.items() if v}
    if not gruppi:
        return []

    def sogni(codici, dd):
        return ((codici(d), bool(gold.at[d, "is_9_category_only"])) for d in dd)

    dal_gold = {s: I.indici(sogni(lambda d: {c: gold.at[d, c] for c in CATEGORIES}, dd))
                for s, dd in gruppi.items()}
    quote, valori = {}, {}
    for k in principali:
        semi = predizioni(fold, k, ids)
        for s, dd in gruppi.items():
            per_seme = [I.indici(sogni(lambda d, pr=pr: pr.get(d) or {}, dd)) for pr in semi]
            q = [I.quota_accordo(I.confronta(dal_gold[s], v, I.SESSO[s]))[0] for v in per_seme]
            q = [x for x in q if x is not None]
            quote[k, s] = statistics.mean(q) if q else None
            valori[k, s] = {n: _media([v[n] for v in per_seme]) for n, _ in I.INDICI}

    L = ["", "## Indici del sognatore", "",
         "Gli indici HVdC calcolati dai codici gold e dai predetti, ognuno letto rispetto alle "
         "norme pubblicate del sesso del sognatore con la *h* di Cohen (fasce di Domhoff: fino a "
         "0.20 piccola, fino a 0.40 media, oltre grande). Quota di indici su cui il resoconto dai "
         "codici predetti dice la stessa cosa (direzione e fascia), media dei semi; esplorativa.", "",
         "| sognatore | sogni | " + " | ".join(principali) + " |", "|---|---|" + "---|" * len(principali)]
    for s, dd in gruppi.items():
        L.append(f"| {s} | {len(dd)} | " + " | ".join(_f(quote[k, s], 2) for k in principali) + " |")

    scelto = rq1 if rq1 in principali else next((k for k in principali if k != S.BASELINE), None)
    if scelto:
        L += ["", f"Il dettaglio per **{scelto}**: valore dal gold / dai predetti (media dei semi), "
              "e *h* fra i due. Sotto 0.20 la differenza e' piccola per gli standard HVdC.", ""]
        for s in gruppi:
            L += [f"**{s}** (norme {'maschili' if I.SESSO[s] == 'M' else 'femminili'})", "",
                  "| indice | norma | gold | predetto | h predetto − gold |", "|---|---|---|---|---|"]
            for n, _ in I.INDICI:
                g, v, norma = dal_gold[s][n], valori[scelto, s][n], I.NORME[I.SESSO[s]].get(n)
                if g is None and v is None:
                    continue
                L.append(f"| {n} | {_f(norma, 2)} | {_f(g, 2)} | {_f(v, 2)} | {_f(I.h(v, g), 2)} |")
            L.append("")
    return L


def _media(x):
    x = [v for v in x if v is not None]
    return statistics.mean(x) if x else None


def _colore(sistema):
    return COLORI.get(S.scomponi(sistema)[0] if sistema != S.BASELINE else S.BASELINE, "#898781")


def grafici(fold, righe_tab, righe_conf, principali, f1c):
    """Due figure per la tesi: i confronti con il loro intervallo, e la F1 per
    categoria. Etichette dirette, perche' due dei quattro colori stanno sotto il
    contrasto 3:1 sullo sfondo, e le tabelle del report sono la vista testuale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cartella = REPORTS / "figures"
    cartella.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#898781", "axes.labelcolor": "#3a3a37",
                         "xtick.color": "#3a3a37", "ytick.color": "#3a3a37"})

    if righe_conf:
        fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(righe_conf) + 0.8))
        for y, (e, d, lo, hi) in enumerate(reversed(righe_conf)):
            ax.plot([lo, hi], [y, y], color="#3a3a37", linewidth=2, solid_capstyle="round")
            ax.plot([d], [y], "o", color="#2a78d6", markersize=7, markeredgecolor="#fcfcfb",
                    markeredgewidth=2)
            ax.text(hi + 0.004, y, f"{d:+.3f}", va="center", fontsize=8, color="#3a3a37")
        ax.axvline(0, color="#898781", linewidth=1)
        ax.set_yticks(range(len(righe_conf)), [e for e, *_ in reversed(righe_conf)])
        ax.set_xlabel("Δ Macro F1 (A − B), intervallo bootstrap al 95 % sui sogni")
        ax.grid(axis="x", color="#e4e3dd", linewidth=0.8)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(cartella / f"final_{fold}_confronti.png", dpi=200, facecolor="#fcfcfb")
        plt.close(fig)

    v1 = [k for k in principali if k == S.BASELINE or k.endswith("_v1_tapt")]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    larghezza = 0.8 / len(v1)
    for j, k in enumerate(v1):
        x = np.arange(len(CATEGORIES)) + (j - (len(v1) - 1) / 2) * larghezza
        ax.bar(x, np.nan_to_num(f1c[k]), width=larghezza - 0.03, color=_colore(k), label=k,
               edgecolor="#fcfcfb", linewidth=1)
    ax.set_xticks(range(len(CATEGORIES)), [c + ("†" if c in RARE else "") for c in CATEGORIES])
    ax.set_ylabel("F1 (media dei semi)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e4e3dd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(v1), loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(cartella / f"final_{fold}_categorie.png", dpi=200, facecolor="#fcfcfb")
    plt.close(fig)


def main_dev():
    print(f"report in {esegui('dev')}")


def main_test():
    print(f"report in {esegui('test')}")


if __name__ == "__main__":
    import sys

    print(f"report in {esegui(sys.argv[1] if len(sys.argv) > 1 else 'dev')}")
