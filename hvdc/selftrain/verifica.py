"""La confidenza separa i codici giusti da quelli sbagliati? (Sessione 15)

    python run.py selftrain verifica

Sul dev, dove il gold c'e'. Un'unita' e' una coppia (sogno, categoria dello
scope); e' giusta se i codici della greedy coincidono col gold come
multinsieme. Per ogni misura di confidenza -- log-probabilita' media e, se il
job l'ha registrato, accordo fra campioni -- l'AUROC dentro ciascuna categoria,
poi la media fra le categorie.

**Dentro la categoria, non sulle coppie mescolate.** Le categorie facili hanno
insieme piu' codici giusti e piu' confidenza: mescolate, l'AUROC salirebbe per
la sola differenza fra categorie, che il peso per categoria gia' conta. Alla
confidenza si chiede l'altra cosa, distinguere dentro una stessa categoria.

Una misura si usa solo se la media e' almeno `SOGLIA`, fissata prima di vedere
i numeri (docs/knowledge_base.md, Task 4).
"""

import json
from collections import Counter

from hvdc.config import CATEGORIES
from hvdc.paths import RESULTS

RISULTATI = RESULTS / "selftrain"
SOGLIA = 0.60
MISURE = ("logprob_cat", "accordo_cat")


def auroc(punteggi, etichette):
    """Probabilita' che un giusto a caso abbia piu' confidenza di uno sbagliato a
    caso (Mann-Whitney, pareggi a meta'). None se manca una delle due classi."""
    pos = [p for p, e in zip(punteggi, etichette) if e]
    neg = [p for p, e in zip(punteggi, etichette) if not e]
    if not pos or not neg:
        return None
    ordinati = sorted(punteggi)
    # rango medio di ogni valore, per i pareggi
    rango, i = {}, 0
    while i < len(ordinati):
        j = i
        while j < len(ordinati) and ordinati[j] == ordinati[i]:
            j += 1
        rango[ordinati[i]] = (i + j + 1) / 2
        i = j
    somma = sum(rango[p] for p in pos)
    return (somma - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def unita(righe, gold):
    """(categoria, confidenze, giusta) per ogni coppia sogno-categoria."""
    for r in righe:
        g = gold.loc[r["dream_id"]]
        for c, codici in r["codici"].items():
            vero = json.loads(g[c]) if isinstance(g[c], str) else (g[c] or [])
            giusta = Counter(codici) == Counter(vero)
            conf = {m: (r.get(m) or {}).get(c) for m in MISURE}
            yield c, conf, giusta


def verifica(chiave):
    from hvdc.finetune.train import carica_fold
    from hvdc.selftrain.pseudo import percorso

    righe = [json.loads(x) for x in percorso(chiave, "dev").read_text(encoding="utf-8").splitlines() if x.strip()]
    gold = carica_fold("dev").set_index("dream_id")
    per_cat = {m: {} for m in MISURE}
    elenco = list(unita(righe, gold))
    for m in MISURE:
        for c in CATEGORIES:
            coppie = [(conf[m], g) for cc, conf, g in elenco if cc == c and conf[m] is not None]
            if coppie:
                a = auroc([p for p, _ in coppie], [g for _, g in coppie])
                if a is not None:
                    per_cat[m][c] = {"auroc": a, "n": len(coppie),
                                     "giuste": sum(g for _, g in coppie)}
    esito = {}
    for m in MISURE:
        valori = [v["auroc"] for v in per_cat[m].values()]
        media = sum(valori) / len(valori) if valori else None
        esito[m] = {"auroc_medio": media, "passa": media is not None and media >= SOGLIA,
                    "per_categoria": per_cat[m]}
    return esito


def main():
    RISULTATI.mkdir(parents=True, exist_ok=True)
    for k in ("gemma3", "t5gemma2", "gemma4"):
        from hvdc.selftrain.pseudo import percorso

        if not percorso(k, "dev").exists():
            print(f"{k}: nessuna pseudo-label sul dev ancora")
            continue
        e = verifica(k)
        (RISULTATI / f"verifica_{k}.json").write_text(json.dumps(e, indent=2), encoding="utf-8")
        print(k + ": " + ", ".join(
            f"{m} {v['auroc_medio']:.3f} ({'passa' if v['passa'] else 'non passa'})"
            for m, v in e.items() if v["auroc_medio"] is not None))


if __name__ == "__main__":
    main()
