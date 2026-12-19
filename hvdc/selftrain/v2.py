"""La v2: uno studente nuovo su gold piu' silver pesato (Sessione 16).

    python -m hvdc.selftrain.v2 --model gemma3 --forma insieme     # il pilota
    python -m hvdc.selftrain.v2 --model gemma3 --forma due_fasi    # il pilota
    python -m hvdc.selftrain.v2 --decidi-forma                   # la regola del pilota
    python -m hvdc.selftrain.v2 --model gemma3 --lr 1e-4          # griglia B, fase 1
    python -m hvdc.selftrain.v2 --model gemma3 --prosegui         # il passo dopo
    python -m hvdc.selftrain.v2 --model gemma3 --seme 1000        # un altro seme
    python -m hvdc.selftrain.v2 --model gemma3 --senza-tapt --seme 42   # la v2 senza TAPT
    python -m hvdc.selftrain.v2 --model gemma3 --silver 10000 --seme 42 # piu' silver
    python -m hvdc.selftrain.v2 --model gemma3 --scegli-silver          # 5.000 o 10.000

Lo studente parte dal modello col TAPT, come la v1, non dalla v1 (knowledge
base, Task 4). Il silver e' il campione pseudo-etichettato dal teacher seme 42,
dopo il filtro strutturale -- JSON leggibile, codici validi, nessun riferimento
a un personaggio assente -- e ogni sua categoria pesa quanto il teacher merita
fiducia su di essa (`hvdc.selftrain.pesi`), per la quota delle cinque codifiche
campionate che concordano con la sua.

Le due forme, che il pilota su Gemma 3 confronta una volta:

- **insieme**: gold e silver mescolati, il silver per `FATTORE_INSIEME`, con la
  stessa regola delle epoche della v1 (fino a 8, scelte sul dev, estese se il
  massimo cade sull'ultima);
- **due_fasi**: prima `EPOCHE_SILVER` epoche sul solo silver, poi il gold come
  la v1, partendo dall'adapter della prima fase.

Nel pilota learning rate e rank sono quelli della v1 dello stesso modello: le
due forme si confrontano a parita' di configurazione. Poi la v2 ha la sua
**griglia B intera**, come la v1 e l'ablazione (deciso il 2026-10-29, qualunque
forma vinca): un solo learning rate e un solo rank per tutto lo studente, anche
nelle due fasi.

**Quanto silver** (deciso il 2026-11-04). Il pilota ha migliorato il dev, e la
regola fissata prima diceva di allargare: la v2 si riaddestra anche su 10.000
sogni, che contengono i 5.000 (`hvdc.selftrain.campione`), alla configurazione
scelta dalla griglia a 5.000, cinque semi, con e senza TAPT. La quantita' si
sceglie sul dev come gli altri iperparametri, con una regola fissata prima dei run
(`regola_taglia`), e la valutazione finale usa quella scelta.
"""

import argparse
import json

from hvdc.config import CATEGORIES, SEED
from hvdc.paths import CHECKPOINTS, RESULTS
from hvdc.salvataggi import scrivi_json

RISULTATI = RESULTS / "selftrain"
FORME = ("insieme", "due_fasi")
#: il peso del silver nella forma congiunta: il valore del piano, non ottimizzato
FATTORE_INSIEME = 0.4
#: la prima fase delle due: 5.000 sogni sono circa 4 volte il gold di train,
#: quindi 2 epoche danno circa i passi di 8 epoche di gold, il budget della v1.
#: Fissato prima del pilota.
EPOCHE_SILVER = 2
#: le quantita' di silver e gli insiemi di pseudo-label che le compongono. Le epoche
#: della prima fase restano 2: piu' silver vuol dire anche piu' passi, ed e' cio' che
#: si misura
TAGLIE = {5000: ("pilota",), 10000: ("pilota", "estensione")}
TAGLIA_PILOTA = 5000
#: entro questa differenza di Macro F1 media sul dev vince il pilota: e' la soglia di
#: parita' della griglia, e meno silver insegna meno lo stile dei singoli sognatori
PARI_TAGLIA = 0.01


def _t(taglia):
    """Il segno della quantita' nei nomi: nessuno per il pilota, che e' venuto prima."""
    return "" if taglia == TAGLIA_PILOTA else f"_{taglia // 1000}k"


def passa_filtro(r):
    """Il filtro strutturale, prima di tutto il resto: JSON leggibile, codici
    validi per la grammatica, e ogni riferimento a un personaggio risolto."""
    valide, totali = r["hcs"]
    return r["parsato"] and r["codici_validi"] and valide == totali


def pesi_del_sogno(pesi, r):
    """Il peso di ogni categoria di un sogno: quanto il teacher merita fiducia
    su quella categoria, per la quota di campioni che concordano con la sua
    codifica (deciso il 2026-10-29). Senza campioni, il solo peso del teacher."""
    accordo = r.get("accordo_cat")
    if not accordo:
        return dict(pesi)
    return {c: w * accordo.get(c, 1.0) for c, w in pesi.items()}


def silver(chiave, fattore, da_tapt=True, taglia=TAGLIA_PILOTA):
    """Le righe del silver pronte per `addestra`: testo, codici, pesi. Senza TAPT,
    pseudo-label e pesi sono quelli del teacher senza TAPT."""
    import pandas as pd

    from hvdc.paths import SILVER_CLEAN_CSV
    from hvdc.selftrain.pesi import file_pesi
    from hvdc.selftrain.pseudo import percorso

    pesi = {c: v["peso"] for c, v in json.loads(
        file_pesi(chiave, da_tapt).read_text(encoding="utf-8")).items()}
    # una categoria senza stima (nessun codice nel dev) non insegna nulla
    pesi = {c: pesi.get(c, 0.0) for c in CATEGORIES}
    righe = [json.loads(x) for insieme in TAGLIE[taglia]
             for x in percorso(chiave, insieme, da_tapt).read_text(encoding="utf-8").splitlines()
             if x.strip()]
    tenute = [r for r in righe if passa_filtro(r)]
    testi = pd.read_csv(SILVER_CLEAN_CSV).set_index("dream_id").text
    df = pd.DataFrame([{"dream_id": r["dream_id"], "text": testi[r["dream_id"]],
                        "is_9_category_only": False,
                        **{c: json.dumps(r["codici"].get(c, [])) for c in CATEGORIES},
                        "pesi": pesi_del_sogno(pesi, r), "fattore": fattore} for r in tenute])
    return df, {"pseudo": len(righe), "tenute": len(tenute)}


def radice(chiave, forma, lr, r, seme=SEED, da_tapt=True, taglia=TAGLIA_PILOTA):
    from hvdc.finetune.train import _suffisso
    from hvdc.tapt.train import nome_lr

    cartella = (forma if da_tapt else f"{forma}_base") + _t(taglia)
    return CHECKPOINTS / f"{chiave}_v2" / cartella / f"{nome_lr(lr)}_r{r}{_suffisso(seme)}"


def addestra_v2(chiave, forma, lr, r, seme=SEED, storia_fase1=None, da_tapt=True,
                taglia=TAGLIA_PILOTA):
    """Uno studente v2 di una forma, a una configurazione. Restituisce (esito, conti).

    `da_tapt=False`: teacher, pseudo-label, pesi e studente tutti senza TAPT."""
    import pandas as pd

    from hvdc.finetune import train as T
    from hvdc.tapt.perplexity import salva

    gold, dev = T.carica_fold("train"), T.carica_fold("dev")
    base = radice(chiave, forma, lr, r, seme, da_tapt, taglia)
    if forma == "insieme":
        s, conti = silver(chiave, FATTORE_INSIEME, da_tapt, taglia)
        esito = T.addestra(chiave, da_tapt=da_tapt, lr=lr, r=r, radice=base,
                           riprendi=True, estendi=True, seme=seme,
                           dati=(pd.concat([gold, s], ignore_index=True), dev))
    else:
        s, conti = silver(chiave, 1.0, da_tapt, taglia)
        prima = T.addestra(chiave, da_tapt=da_tapt, lr=lr, r=r, epoche=EPOCHE_SILVER,
                           radice=base / "fase1", riprendi=True, estendi=False,
                           seme=seme, dati=(s, dev), valuta_da=EPOCHE_SILVER)
        if storia_fase1 is not None:
            salva(storia_fase1, prima["storia"])
        esito = T.addestra(chiave, da_tapt=da_tapt, lr=lr, r=r, radice=base,
                           riprendi=True, estendi=True, seme=seme, dati=(gold, dev),
                           inizia_da=base / "fase1" / f"epoca{EPOCHE_SILVER}")
    return esito, conti


def _riassunto(chiave, etichetta, esito, conti):
    v = next(x for x in esito["storia"] if x["epoca"] == esito["epoca_migliore"])
    print(f"\n{chiave} v2 {etichetta}: {conti['tenute']}/{conti['pseudo']} sogni del silver "
          f"dopo il filtro; epoca migliore {esito['epoca_migliore']}, Macro F1 dev "
          f"{v['macro_f1_dev']:.4f}")


def esegui(chiave, forma, seme=SEED):
    """Il pilota: la forma alla configurazione della v1 dello stesso modello."""
    from hvdc.finetune import train as T
    from hvdc.finetune.run import METRICHE
    from hvdc.tapt.perplexity import salva

    m = json.loads(METRICHE.read_text(encoding="utf-8"))[f"{chiave}_tapt"]
    esito, conti = addestra_v2(
        chiave, forma, m["lr"], m["r"], seme,
        storia_fase1=RISULTATI / f"storia_{chiave}_v2_{forma}_fase1{T._suffisso(seme)}.json")
    salva(RISULTATI / f"storia_{chiave}_v2_{forma}{T._suffisso(seme)}.json", esito["storia"])
    _riassunto(chiave, f"{forma} (pilota) seme {seme}", esito, conti)
    return esito


# --- dopo il pilota: la forma, la griglia B, i semi -----------------------------

#: la forma scelta dal pilota, e poi le configurazioni scelte dalla griglia
FORMA = RISULTATI / "forma_v2.json"
METRICHE_V2 = RISULTATI / "v2_metrics.json"
#: le storie della griglia della v2, nel formato che `hvdc.finetune.griglia` legge
GRIGLIA = RISULTATI / "griglia"
CONDIZIONE = "v2"
PILOTA = "gemma3"


def decidi_forma():
    """La regola del pilota, fissata prima: vince la forma con la Macro F1 dev
    piu' alta su Gemma 3, seme 42; entro la soglia della griglia vincono le due
    fasi, che hanno un numero arbitrario in meno."""
    from hvdc.finetune import griglia as G

    punti = {}
    for forma in FORME:
        f = RISULTATI / f"storia_{PILOTA}_v2_{forma}.json"
        if not f.exists():
            raise SystemExit(f"pilota incompleto: manca {f.name}")
        punti[forma] = G.punteggio(json.loads(f.read_text(encoding="utf-8")))
    scelta = "insieme" if punti["insieme"] - punti["due_fasi"] >= G.SOGLIA else "due_fasi"
    FORMA.write_text(json.dumps({"forma": scelta, "pilota": punti}, indent=2), encoding="utf-8")
    print(f"pilota {punti}: forma {scelta}")
    return scelta


def forma_scelta():
    if not FORMA.exists():
        raise SystemExit("la forma non e' ancora decisa: prima --decidi-forma, dopo il pilota")
    return json.loads(FORMA.read_text(encoding="utf-8"))["forma"]


def storia_griglia(chiave, lr, r):
    from hvdc.tapt.train import nome_lr

    return GRIGLIA / f"storia_{chiave}_{CONDIZIONE}_{nome_lr(lr)}_r{r}.json"


def storia_seme(chiave, lr, r, seme, taglia=TAGLIA_PILOTA):
    from hvdc.tapt.train import nome_lr

    return (RISULTATI / "semi"
            / f"storia_{chiave}_{CONDIZIONE}{_t(taglia)}_{nome_lr(lr)}_r{r}_s{seme}.json")


def predizioni(chiave, seme, taglia=TAGLIA_PILOTA, da_tapt=True):
    """Le predizioni sul dev dell'epoca scelta, dove la valutazione finale le legge."""
    if da_tapt:
        return RISULTATI / "predizioni" / f"{chiave}_v2{_t(taglia)}_s{seme}.json"
    return SENZA_TAPT / f"predizioni_{chiave}_v2base{_t(taglia)}_s{seme}.json"


def _copia_predizioni(chiave, forma, lr, r, seme, da_tapt, taglia, storia):
    import shutil

    from hvdc.finetune.train import migliore

    e = migliore(storia)
    sorgente = radice(chiave, forma, lr, r, seme, da_tapt, taglia) / f"epoca{e}" / "predizioni_dev.json"
    if sorgente.exists():
        destinazione = predizioni(chiave, seme, taglia, da_tapt)
        destinazione.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sorgente, destinazione)


def griglia_run(chiave, lr, r):
    """Un punto della griglia B della v2, nella forma scelta dal pilota."""
    from hvdc.tapt.perplexity import salva
    from hvdc.tapt.train import nome_lr

    forma = forma_scelta()
    esito, conti = addestra_v2(
        chiave, forma, lr, r,
        storia_fase1=GRIGLIA / "fase1" / f"storia_{chiave}_{CONDIZIONE}_{nome_lr(lr)}_r{r}.json")
    salva(storia_griglia(chiave, lr, r), esito["storia"])
    _riassunto(chiave, f"{forma} lr {lr:g} r {r}", esito, conti)
    return esito


def scelta_registrata(chiave, run):
    """La voce di `v2_metrics.json` per una configurazione scelta dalla griglia."""
    from hvdc.finetune import griglia as G
    from hvdc.finetune.train import migliore

    _, lr, r = G.prossimo_passo(run, chiave, CONDIZIONE, G.divergenti(CONDIZIONE))
    storia = run[(chiave, CONDIZIONE)][(lr, r)]
    e = migliore(storia)
    v = next(x for x in storia if x["epoca"] == e)
    return {"forma": forma_scelta(), "lr": lr, "r": r, "epoca": e,
            "macro_f1_dev": v["macro_f1_dev"], "scheda": v.get("scheda"),
            "griglia": {f"{x:g}/r{y}": G.punteggio(s)
                        for (x, y), s in sorted(run[(chiave, CONDIZIONE)].items())}}


def prosegui(chiave):
    """Il passo dopo della griglia B della v2: stesse regole e stessa soglia della
    v1 e dell'ablazione, regola del bordo condivisa fra i tre modelli."""
    from hvdc.finetune import griglia as G

    run = G.carica_run(GRIGLIA)
    passo = G.prossimo_passo(run, chiave, CONDIZIONE, G.divergenti(CONDIZIONE))
    print(f"{chiave} v2: {passo}")
    if passo[0] == "addestra":
        griglia_run(chiave, passo[1], passo[2])
    elif passo[0] == "scegli":
        tutto = json.loads(METRICHE_V2.read_text(encoding="utf-8")) if METRICHE_V2.exists() else {}
        prima, nuova = tutto.get(chiave, {}), scelta_registrata(chiave, run)
        # la scelta della quantita' di silver resta, se la configurazione non cambia:
        # se cambia (una divergenza), era stata fatta su semi che non contano piu'
        if (prima.get("lr"), prima.get("r")) != (nuova["lr"], nuova["r"]):
            prima = {k: v for k, v in prima.items() if k != "silver"}
        tutto[chiave] = {**prima, **nuova}
        scrivi_json(METRICHE_V2, tutto, indent=2)
        v = tutto[chiave]
        # il seme 42 a 5.000 e' il run della griglia: le sue predizioni vanno dove
        # la valutazione finale le cerca, come quelle degli altri semi
        _copia_predizioni(chiave, v["forma"], v["lr"], v["r"], SEED, True, TAGLIA_PILOTA,
                          run[(chiave, CONDIZIONE)][(v["lr"], v["r"])])
        print(f"{chiave} v2: scelto lr {v['lr']:g} r {v['r']} epoca {v['epoca']}, "
              f"Macro F1 dev {v['macro_f1_dev']:.4f}")
    return passo


def configurazione(chiave):
    if not METRICHE_V2.exists() or chiave not in json.loads(METRICHE_V2.read_text(encoding="utf-8")):
        raise SystemExit(f"{chiave} v2: nessuna configurazione scelta, prima va chiusa la griglia")
    return json.loads(METRICHE_V2.read_text(encoding="utf-8"))[chiave]


def ripeti(chiave, seme, taglia=TAGLIA_PILOTA):
    """La configurazione scelta della v2 riaddestrata con un altro seme, o su un'altra
    quantita' di silver."""
    from hvdc.tapt.perplexity import salva

    m = configurazione(chiave)
    f = storia_seme(chiave, m["lr"], m["r"], seme, taglia)
    # anche la fase silver: e' li' che la regola della divergenza guarda per prima
    esito, conti = addestra_v2(chiave, m["forma"], m["lr"], m["r"], seme, taglia=taglia,
                               storia_fase1=f.parent / "fase1" / f.name)
    salva(storia_seme(chiave, m["lr"], m["r"], seme, taglia), esito["storia"])
    _copia_predizioni(chiave, m["forma"], m["lr"], m["r"], seme, True, taglia, esito["storia"])
    _riassunto(chiave, f"{m['forma']} lr {m['lr']:g} r {m['r']} seme {seme}, silver {taglia}",
               esito, conti)
    return esito


def medie_dev(chiave, taglia):
    """La Macro F1 sul dev dell'epoca scelta, seme per seme; None se ne manca uno."""
    from hvdc.finetune.train import SEMI_EXTRA, migliore

    m = configurazione(chiave)
    valori = []
    for seme in (SEED, *SEMI_EXTRA):
        if seme == SEED and taglia == TAGLIA_PILOTA:
            valori.append(m["macro_f1_dev"])   # il seme 42 del pilota e' quello della griglia
            continue
        f = storia_seme(chiave, m["lr"], m["r"], seme, taglia)
        if not f.exists():
            return None
        storia = json.loads(f.read_text(encoding="utf-8"))
        e = migliore(storia)
        valori.append(next(x for x in storia if x["epoca"] == e)["macro_f1_dev"])
    return valori


def regola_taglia(medie):
    """{taglia: Macro F1 media sul dev} -> la taglia scelta. Fissata il 2026-11-04, prima
    dei run da 10.000: vince la media piu' alta, ed entro `PARI_TAGLIA` il pilota."""
    if medie[10000] - medie[TAGLIA_PILOTA] > PARI_TAGLIA:
        return 10000
    return TAGLIA_PILOTA


def scegli_silver(chiave):
    """Applica la regola con cinque semi per quantita' e la registra in `v2_metrics.json`.
    La v2 senza TAPT segue la scelta della v2 col TAPT, come ne segue la configurazione."""
    import numpy as np

    valori = {t: medie_dev(chiave, t) for t in TAGLIE}
    mancano = [t for t, v in valori.items() if v is None]
    if mancano:
        raise SystemExit(f"{chiave} v2: mancano semi per il silver {mancano}")
    medie = {t: float(np.mean(v)) for t, v in valori.items()}
    scelta = regola_taglia(medie)
    tutto = json.loads(METRICHE_V2.read_text(encoding="utf-8"))
    tutto[chiave]["silver"] = {"scelta": scelta, "pari": PARI_TAGLIA,
                               "medie": {str(t): v for t, v in medie.items()},
                               "per_seme": {str(t): v for t, v in valori.items()}}
    scrivi_json(METRICHE_V2, tutto, indent=2)
    print(f"{chiave} v2: silver {scelta} ("
          + ", ".join(f"{t}: {v:.4f}" for t, v in medie.items()) + ")")
    return scelta


def taglia_scelta(chiave):
    """La quantita' di silver della v2 che va sul test; il pilota finche' non si sceglie."""
    if not METRICHE_V2.exists():
        return TAGLIA_PILOTA
    return (json.loads(METRICHE_V2.read_text(encoding="utf-8")).get(chiave, {})
            .get("silver", {}).get("scelta", TAGLIA_PILOTA))


#: la v2 senza TAPT (deciso il 2026-11-01): esplorativa, alla configurazione scelta dalla
#: griglia della v2 col TAPT, senza una griglia sua, cinque semi
SENZA_TAPT = RISULTATI / "senza_tapt"


def storia_senza_tapt(chiave, lr, r, seme, taglia=TAGLIA_PILOTA):
    from hvdc.tapt.train import nome_lr

    return SENZA_TAPT / f"storia_{chiave}_v2base{_t(taglia)}_{nome_lr(lr)}_r{r}_s{seme}.json"


def senza_tapt(chiave, seme, taglia=TAGLIA_PILOTA):
    """La v2 senza TAPT: teacher v1 senza TAPT, le sue pseudo-label e i suoi pesi,
    studente dal modello base, alla configurazione della v2 col TAPT.

    Chiude il disegno 2 x 2 (TAPT si'/no, self-training si'/no) senza una seconda
    griglia: un revisore chiede l'interazione, non un'altra ricerca degli
    iperparametri. La griglia ereditata favorisce, se mai, la v2 col TAPT, e lo si
    dichiara. Le predizioni sul dev dell'epoca migliore restano accanto alla storia.
    """
    from hvdc.tapt.perplexity import salva

    m = configurazione(chiave)
    f = storia_senza_tapt(chiave, m["lr"], m["r"], seme, taglia)
    esito, conti = addestra_v2(chiave, m["forma"], m["lr"], m["r"], seme, da_tapt=False,
                               taglia=taglia, storia_fase1=f.parent / "fase1" / f.name)
    salva(storia_senza_tapt(chiave, m["lr"], m["r"], seme, taglia), esito["storia"])
    _copia_predizioni(chiave, m["forma"], m["lr"], m["r"], seme, False, taglia, esito["storia"])
    _riassunto(chiave, f"senza TAPT, {m['forma']} lr {m['lr']:g} r {m['r']} seme {seme}, "
               f"silver {taglia}", esito, conti)
    return esito


def main(argv=None):
    from hvdc.finetune import griglia as G
    from hvdc.finetune.train import RANK_GRIGLIA, SEMI_EXTRA

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("gemma3", "t5gemma2", "gemma4"))
    ap.add_argument("--forma", choices=FORME, help="il pilota: questa forma alla configurazione della v1")
    ap.add_argument("--decidi-forma", action="store_true", help="applica la regola del pilota")
    ap.add_argument("--lr", type=float, help="un punto della fase 1 della griglia della v2")
    ap.add_argument("--rank", type=int, default=RANK_GRIGLIA[0], choices=RANK_GRIGLIA)
    ap.add_argument("--prosegui", action="store_true", help="il passo dopo della griglia della v2")
    ap.add_argument("--seme", type=int, choices=(SEED, *SEMI_EXTRA),
                    help="la configurazione scelta della v2 con un altro seme")
    ap.add_argument("--senza-tapt", action="store_true",
                    help="con --seme: la v2 senza TAPT, alla configurazione della v2 col TAPT")
    ap.add_argument("--silver", type=int, default=TAGLIA_PILOTA, choices=tuple(TAGLIE),
                    help="con --seme: quanti sogni di silver")
    ap.add_argument("--scegli-silver", action="store_true",
                    help="la regola fra le quantita' di silver, cinque semi ciascuna")
    a = ap.parse_args(argv)
    if a.decidi_forma:
        decidi_forma()
        return
    if not a.model:
        ap.error("serve --model")
    if a.silver != TAGLIA_PILOTA and a.seme is None:
        ap.error("--silver vuole --seme")
    if a.scegli_silver:
        scegli_silver(a.model)
    elif a.forma:
        esegui(a.model, a.forma)
    elif a.prosegui:
        prosegui(a.model)
    elif a.senza_tapt:
        if a.seme is None:
            ap.error("--senza-tapt vuole --seme")
        senza_tapt(a.model, a.seme, a.silver)
    elif a.seme is not None:
        if a.seme == SEED and a.silver == TAGLIA_PILOTA:
            ap.error("il seme 42 della v2 col TAPT e' quello della griglia")
        ripeti(a.model, a.seme, a.silver)
    elif a.lr is not None:
        if a.lr not in G.ammessi(G.carica_run(GRIGLIA), CONDIZIONE):
            ap.error(f"--lr {a.lr:g} fuori dalla griglia della v2")
        griglia_run(a.model, a.lr, a.rank)
    else:
        ap.error("serve --forma, --lr, --prosegui o --seme")


if __name__ == "__main__":
    main()
