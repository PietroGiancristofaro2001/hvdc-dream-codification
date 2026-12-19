"""Il caso reale (Appendice A): il profilo di Barb Sanders dai suoi sogni non annotati.

    python -m hvdc.reporting.caso --sistema t5gemma2_v1_tapt      # sul cluster: le predizioni
    python -m hvdc.reporting.caso --sistema t5gemma2_v1_tapt --profilo   # ovunque: il testo

Barb Sanders e' la sognatrice piu' studiata di DreamBank: circa 4.000 sogni nel silver
(`Barb Sanders` e `Barb Sanders #2`), nessuno nel gold dopo la deduplicazione, e un'analisi
pubblicata da Domhoff su piu' di tremila suoi sogni. E' cio' che uno psicologo farebbe col
sistema: dare molti sogni di una persona e leggerne il profilo. Il confronto e' con cio' che
Domhoff ne ha scritto, a parole, non con un gold che qui non c'e'.

Il silver non ha uno scope di annotazione: si codifica con lo schema a 13, come nella
pseudo-etichettatura. Le predizioni si scrivono a blocchi, un job interrotto riparte.
"""

import argparse
import json

from hvdc.config import SEED
from hvdc.paths import REPORTS, RESULTS

COLLEZIONI = ("Barb Sanders", "Barb Sanders #2")
#: la finestra di lunghezza del campione di Domhoff (2003, cap. 5): gli indici "almeno uno"
#: crescono con la lunghezza del sogno, e fuori da 50-300 parole il confronto non regge
PAROLE = (50, 300)
CARTELLA = RESULTS / "reporting"

#: la h contro le norme femminili pubblicata per il campione baseline di 250 sogni:
#: Domhoff (2003, cap. 5) e Domhoff & Schneider (2008) dove ci sono, Domhoff & Schneider
#: (2015, tab. 2) per il resto. Quattro righe del 2015 non tornano col libro (aggressore,
#: aggressione fisica, A/F, befriender: docs/ricerche, note su Barb Sanders): per le tre
#: col valore del libro si usa quello; aggressione fisica resta fuori
PUBBLICATI = {
    "a_c": .21, "f_c": .24, "s_c": .19, "aggr_amic_pct": -.05, "aggressore_pct": .36,
    "befriender_pct": .11, "amici_pct": -.49, "sogni_sessualita": .55,
    "maschi_pct": .11, "familiarita_pct": -.45, "famiglia_pct": -.05, "animali_pct": .11,
    "sfortune_corporee_pct": -.13, "emozioni_negative_pct": .16, "successo_pct": .34,
    "sogni_aggressione": .19, "sogni_amicizia": .22, "sogni_sfortuna": .19,
    "sogni_buona_sorte": -.19, "sogni_successo": -.05, "sogni_fallimento": -.20,
}
BLOCCO = 64


def percorso(sistema, seme=SEED):
    return CARTELLA / f"caso_barb_{sistema}_s{seme}.jsonl"


def sogni(sistema=None):
    """I sogni del caso. Per una v2, senza quelli pseudo-etichettati del suo silver: il
    modello li ha visti in addestramento coi codici del teacher (95 dei 2.676). Il testo,
    senza codici, lo hanno visto tutti i sistemi col TAPT: e' pre-addestramento non
    supervisionato, e si dichiara."""
    import pandas as pd

    from hvdc.paths import SILVER_CLEAN_CSV

    s = pd.read_csv(SILVER_CLEAN_CSV)
    s = s[s.collection_name.isin(COLLEZIONI) & s.word_count.between(*PAROLE)]
    if sistema and sistema.endswith("_v2"):
        from hvdc.selftrain import campione

        s = s[~s.dream_id.isin(set(campione.carica(velocita=False)))]
    return [{"dream_id": r.dream_id, "text": r.text, "is_9_category_only": False}
            for r in s.itertuples()]


def predici(sistema, seme=SEED):
    from peft import PeftModel

    from hvdc.final.genera import checkpoint
    from hvdc.final.sistemi import scomponi
    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera

    destinazione = percorso(sistema, seme)
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    fatti = set()
    if destinazione.exists():
        fatti = {json.loads(x)["dream_id"] for x in destinazione.read_text(encoding="utf-8").splitlines() if x}
    righe = [r for r in sogni(sistema) if r["dream_id"] not in fatti]
    print(f"{sistema}: {len(fatti)} gia' fatti, {len(righe)} da fare")
    if not righe:
        return destinazione
    cartella, da_tapt = checkpoint(sistema, seme)
    base, tok = T.carica(scomponi(sistema)[0], da_tapt=da_tapt)
    modello = PeftModel.from_pretrained(base, cartella)
    modello.eval()
    for b in range(0, len(righe), BLOCCO):
        esiti = genera(modello, tok, righe[b:b + BLOCCO], device="cuda")
        with destinazione.open("a", encoding="utf-8") as f:
            for dream_id, codici, _, _ in esiti:
                f.write(json.dumps({"dream_id": dream_id, "codici": codici}, ensure_ascii=False) + "\n")
        print(f"  {b + len(esiti)}/{len(righe)}", flush=True)
    return destinazione


def profilo(sistema, seme=SEED):
    """Il testo del profilo, in `reports/caso_barb_sanders.md`."""
    from hvdc.reporting.testo import profilo_sognatore

    # solo i sogni nella finestra di lunghezza, anche se le predizioni ne hanno di piu'
    # (il primo giro li codificava tutti)
    dentro = {r["dream_id"] for r in sogni(sistema)}
    righe = [r for x in percorso(sistema, seme).read_text(encoding="utf-8").splitlines() if x
             and (r := json.loads(x))["dream_id"] in dentro]
    testo = profilo_sognatore([(r["codici"], False) for r in righe], "F",
                              f"Barb Sanders ({len(righe)} unannotated dreams, codes predicted by "
                              f"{sistema}, seed {seme})")
    from hvdc.eval import indici as I

    valori = I.indici([(r["codici"], False) for r in righe])
    tab = ["| indice | h pubblicata (baseline 250) | h predetta | stessa lettura |", "|---|---|---|---|"]
    uguali = 0
    for k, hp in PUBBLICATI.items():
        hm = I.h(valori.get(k), I.NORME["F"].get(k))
        if hm is None:
            continue
        lp = "=" if I.fascia(hp) == "piccola" else ("+" if hp > 0 else "-"), I.fascia(hp)
        lm = "=" if I.fascia(hm) == "piccola" else ("+" if hm > 0 else "-"), I.fascia(hm)
        uguali += lp == lm
        tab.append(f"| {k} | {hp:+.2f} ({lp[1]}) | {hm:+.2f} ({lm[1]}) | {'si' if lp == lm else 'no'} |")
    n = len(tab) - 2
    confronto = "\n".join(tab) + f"\n\nStessa direzione e fascia di Domhoff: {uguali} indici su {n}."
    destinazione = REPORTS / "caso_barb_sanders.md"
    destinazione.write_bytes(f"""# Caso reale: Barb Sanders

Generato da `python -m hvdc.reporting.caso --sistema {sistema} --profilo`. Codici predetti sui
sogni non annotati del silver; nessun gold. Da leggere accanto a cio' che Domhoff ha
pubblicato su di lei, non come misura.

```
{testo}
```

## Contro il profilo pubblicato

La *h* contro le norme femminili, pubblicata da Domhoff per il campione baseline di 250 sogni
(fonti in `PUBBLICATI`, `hvdc/reporting/caso.py`), e quella dai codici predetti. Stessa
lettura = stessa direzione e stessa fascia (piccola senza direzione). Campioni diversi: il
suo e' la baseline codificata a mano, questo sono i sogni non annotati della stessa serie,
nella stessa finestra di 50-300 parole.

{confronto}
""".encode("utf-8"))
    print(f"profilo in {destinazione}")
    return testo


def main(argv=None):
    from hvdc.final import sistemi as S

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sistema", required=True, choices=S.tutti())
    ap.add_argument("--seme", type=int, default=SEED)
    ap.add_argument("--profilo", action="store_true", help="solo il testo, dalle predizioni salvate")
    a = ap.parse_args(argv)
    if a.profilo:
        profilo(a.sistema, a.seme)
    else:
        predici(a.sistema, a.seme)


if __name__ == "__main__":
    main()
