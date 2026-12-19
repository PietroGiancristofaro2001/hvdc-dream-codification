"""Il report della XAI, dai riassunti dei run -> reports/xai_report.md (Sessione 21).

    python run.py xai dev      # il dev
    python run.py xai test     # il test e' aperto dal 2026-11-09

Legge solo `results/xai/<fold>/*_riassunto.json` e `*_rumore.json`, quindi gira ovunque.
Un sistema senza riassunto non compare; una sezione senza dati lo dice.
"""

import json
import sys

from hvdc.paths import REPORTS, RESULTS
from hvdc.xai.fedelta import TIPI

CARTELLA = RESULTS / "xai"
NOMI_TIPI = {"comp": "comprehensiveness", "suff": "sufficiency",
             "soft_comp": "comprehensiveness soft", "soft_suff": "sufficiency soft"}


def carica(fold):
    cartella = CARTELLA / fold
    riassunti = {f.name.removesuffix("_riassunto.json"): json.loads(f.read_text(encoding="utf-8"))
                 for f in sorted(cartella.glob("*_riassunto.json"))} if cartella.exists() else {}
    rumori = {f.name.removesuffix("_rumore.json"): json.loads(f.read_text(encoding="utf-8"))
              for f in sorted(cartella.glob("*_rumore.json"))} if cartella.exists() else {}
    return riassunti, rumori


def _g(x, n=3):
    return "—" if x is None else f"{x:+.{n}f}"


def _cella(v):
    """Guadagno sul caso con intervallo, e un segno se il Wilcoxon e' sotto 0,05."""
    if not v:
        return "—"
    segno = " *" if v["p_wilcoxon"] < 0.05 else ""
    return f"{_g(v['guadagno'])} [{_g(v['ic95'][0])}, {_g(v['ic95'][1])}]{segno}"


def sezione_rumore(rumori):
    if not rumori:
        return "Nessuna misura del rumore."
    righe = ["| run | rumore p95 | occlusione migliore, mediana | migliori sopra il rumore | "
             "occlusioni sopra il rumore |", "|---|---|---|---|---|"]
    for k, r in rumori.items():
        righe.append(f"| {k} | {r['rumore']['p95']:.3f} | {r['occlusione_migliore']['mediana']:.2f} | "
                     f"{r['quota_migliori_sopra_p95_rumore']:.0%} | "
                     f"{r['quota_occlusioni_sopra_p95_rumore']:.0%} |")
    return "\n".join(righe)


def sezione_fedelta(riassunti, chiave="fedelta"):
    out = []
    for k, r in riassunti.items():
        f = r.get(chiave, {})
        if not f:
            continue
        out.append(f"### {k} ({r['sogni']} sogni, {r['codici']} codici)\n")
        out.append("| metodo | " + " | ".join(NOMI_TIPI[t] for t in TIPI) + " |")
        out.append("|---|" + "---|" * len(TIPI))
        for metodo, per_tipo in f.items():
            out.append(f"| {metodo} | " + " | ".join(_cella(per_tipo.get(t, {}).get("tutti"))
                                                   for t in TIPI) + " |")
        out.append("")
    return "\n".join(out) or "Nessun riassunto."


def sezione_categorie(riassunti, tipo="soft_comp"):
    out = []
    for k, r in riassunti.items():
        f = r.get("fedelta", {})
        if not f:
            continue
        categorie = sorted({c for m in f.values() for c in m.get(tipo, {}) if c != "tutti"})
        out.append(f"### {k}\n")
        out.append("| metodo | " + " | ".join(categorie) + " |")
        out.append("|---|" + "---|" * len(categorie))
        for metodo, per_tipo in f.items():
            v = per_tipo.get(tipo, {})
            out.append(f"| {metodo} | " + " | ".join(
                _g(v[c]["guadagno"], 2) + (" *" if v[c]["p_wilcoxon"] < 0.05 else "")
                if c in v else "—" for c in categorie) + " |")
        out.append("")
    return "\n".join(out) or "Nessun riassunto."


def _per_metodo(riassunti, chiave, campo, formato):
    tutti = [k for k, r in riassunti.items() if chiave in r]
    if not tutti:
        return f"Non ancora misurato (`--{chiave}`)."
    metodi = sorted({m for k in tutti for m in riassunti[k][chiave]})
    righe = ["| metodo | " + " | ".join(tutti) + " |", "|---|" + "---|" * len(tutti)]
    for m in metodi:
        righe.append(f"| {m} | " + " | ".join(
            formato(riassunti[k][chiave][m].get(campo)) if m in riassunti[k][chiave] else "—"
            for k in tutti) + " |")
    return "\n".join(righe)


def sezione_sonde(riassunti):
    tutti = [k for k, r in riassunti.items() if "sonde" in r]
    if not tutti:
        return "Non ancora misurato (`--sonde`)."
    out = []
    for k in tutti:
        for nome, s in riassunti[k]["sonde"].items():
            out.append(f"**{k}, sonda {nome}:** il codice e' comparso in {s['comparsi']} sogni "
                       f"su {s['provati']}.\n")
            if s["metodi"]:
                out.append("| metodo | parola attesa prima | rango mediano | quota della massa |")
                out.append("|---|---|---|---|")
                for m, v in s["metodi"].items():
                    out.append(f"| {m} | {v['prima']:.0%} | {v['rango_mediano']:.0f} | "
                               f"{v['quota_massa_media']:.0%} |")
                out.append("")
    return "\n".join(out)


def sezione_naopc(riassunti):
    tutti = [k for k, r in riassunti.items() if "naopc" in r]
    if not tutti:
        return "Non ancora misurato (`--naopc`)."
    righe = ["| run | metodo | NAOPC comprehensiveness | NAOPC sufficiency | codici |",
             "|---|---|---|---|---|"]
    for k in tutti:
        for m, v in riassunti[k]["naopc"].items():
            righe.append(f"| {k} | {m} | {v.get('comp', {}).get('media', float('nan')):.2f} | "
                         f"{v.get('suff', {}).get('media', float('nan')):.2f} | "
                         f"{v.get('comp', {}).get('n', 0)} |")
    return "\n".join(righe)


#: le regole di scelta sul dev, fissate il 2026-11-01 prima di vedere i riassunti
#: (preregistrazione-v2). Il criterio e' la comprehensiveness soft: la dura favorisce
#: l'occlusione per costruzione (Ju et al. 2022)
CRITERIO = "soft_comp"


def _guadagno(r, metodo):
    v = r.get("fedelta", {}).get(metodo, {}).get(CRITERIO, {}).get("tutti")
    return None if v is None else v["guadagno"]


def scelte(r):
    """Per un riassunto del dev: l'aggregazione dell'attention e il metodo delle evidenze.

    Fra le aggregazioni con le curve di fedelta' (le teste migliori ne sono fuori: non
    hanno curve) vince quella col guadagno sul caso piu' alto in comprehensiveness soft;
    fra tutti i metodi, lo stesso criterio sceglie quello delle parole mostrate al lettore.
    """
    metodi = [m for m in r.get("fedelta", {}) if _guadagno(r, m) is not None]
    att = [m for m in metodi if m.startswith("att_")]
    migliore = (lambda xs: max(xs, key=lambda m: _guadagno(r, m)) if xs else None)
    return {"attention": migliore(att), "evidenze": migliore(metodi)}


def sezione_scelte(riassunti):
    righe = ["| run | aggregazione dell'attention | metodo delle evidenze | soglia del rumore |",
             "|---|---|---|---|"]
    for k, r in riassunti.items():
        s = scelte(r)
        if s["evidenze"] is None:
            continue
        righe.append(f"| {k} | {s['attention'] or '—'} | {s['evidenze']} | "
                     f"{'si' if s['evidenze'] == 'occlusione' else 'no (solo parole positive)'} |")
    return "\n".join(righe) if len(righe) > 2 else "Nessun riassunto."


def testo(fold, riassunti, rumori):
    def perc(x):
        return "—" if x is None else f"{x:.0%}"

    def rho(x):
        return "—" if x is None else f"{x:.2f}"

    return f"""# XAI — fedelta' delle spiegazioni ({fold})

Generato da `python run.py xai {fold}`. Disegno e
motivazioni in [`knowledge_base.md`](../docs/knowledge_base.md), Task 7.

**Come si legge.** Ogni cella e' il **guadagno sul caso**: quanto il metodo fa meglio di
punteggi casuali sugli stessi codici, nella media delle soglie 1/5/10/20/50 % (AOPC, in
log-prob). Positivo = meglio del caso, per la comprehensiveness come per la sufficiency.
Fra parentesi l'intervallo al 95 % ricampionando i sogni; * = Wilcoxon sui codici p < 0,05.
I numeri si confrontano **dentro** un modello: fra architetture solo con NAOPC.

## Le scelte del dev

Regola fissata prima dei risultati: vince il guadagno sul caso piu' alto in
comprehensiveness soft, per l'aggregazione dell'attention e per il metodo delle evidenze.
Valgono sul dev e si congelano prima del test.

{sezione_scelte(riassunti) if fold == "dev" else "Congelate sul dev."}

## Il rumore del lotto

Quanto cambia il log-prob dello stesso ingresso secondo il lotto, contro le occlusioni vere.

{sezione_rumore(rumori)}

## Fedelta' per metodo, tutti i codici predetti

{sezione_fedelta(riassunti)}

## Fedelta' sui soli codici corretti

{sezione_fedelta(riassunti, "fedelta_corretti")}

## Per categoria (comprehensiveness soft)

Esplorativo; categorie con almeno 10 codici.

{sezione_categorie(riassunti)}

## Prova di sanita' (Adebayo et al. 2018)

Spearman mediana fra la mappa col modello addestrato e quella con l'adapter LoRA spento.
Vicina a 1 vuol dire che il metodo legge il testo, non il modello.

{_per_metodo(riassunti, "sanita", "spearman_mediana", rho)}

## Sonde controfattuali

{sezione_sonde(riassunti)}

## Sopravvivenza alla rigenerazione (secondaria)

Quota dei codici ancora predetti dopo aver tolto il 20 % delle parole in cima alla mappa.
Piu' bassa = la mappa indica parole che servono davvero; si confronta con `caso`.

{_per_metodo(riassunti, "sopravvivenza", "sopravvive", perc)}

## NAOPC (esplorativo)

L'AOPC fra il peggiore e il migliore ordinamento trovati per ogni codice (Edin et al. 2025):
1 = come il migliore. E' l'unico numero confrontabile fra architetture.

{sezione_naopc(riassunti)}
"""


def main(fold="dev"):
    riassunti, rumori = carica(fold)
    destinazione = REPORTS / ("xai_report.md" if fold == "dev" else f"xai_report_{fold}.md")
    destinazione.write_bytes(testo(fold, riassunti, rumori).encode("utf-8"))
    print(f"report in {destinazione}")


def main_test():
    main("test")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
