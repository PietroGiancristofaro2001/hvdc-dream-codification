"""Gli indici HVdC di un sognatore, e il confronto fra gli indici dai codici gold e
quelli dai codici predetti (pre-registrato il 2026-10-31, `knowledge_base.md` §7).

La Macro F1 dice quanti codici sono giusti; non dice se il profilo di un
sognatore -- cio' che uno psicologo legge -- resta lo stesso. Gli errori dei
singoli sogni possono compensarsi su decine di sogni, o sommarsi se vanno tutti
nella stessa direzione. Qui lo si misura: lo stesso indice dai codici gold e da
quelli predetti, ciascuno confrontato con le norme pubblicate tramite la *h* di
Cohen, e la quota di indici su cui direzione e fascia coincidono.

Formule e norme sono quelle di Domhoff (<https://dreams.ucsc.edu/Norms/>,
verificate il 2026-10-31): le definizioni sono state ricontrollate rifacendo i
conti sulle tabelle di frequenza delle norme (per esempio aggressore % =
100 / (100 + 154) = 0.39, pubblicato 40 %). Le fasce di *h* sono quelle di
Domhoff & Schneider (1999) per i sogni: fino a 0.20 piccola, fino a 0.40 media,
oltre grande.

Tre norme non sono nella tabella riassuntiva e sono ricavate dalle frequenze
delle stesse pagine: famiglia %, gruppi % e autonegativita' %. Lo striving non
ha norma pubblicata: si confronta gold contro predetto, senza *h* dalle norme.
"""

from __future__ import annotations

import math

from hvdc.eval.codes import DREAMER, parse, split_actor

#: le identita' familiari: famiglia (I), parenti (II), conosciuti (III), noti (IV)
FAMIGLIA = set("FMXBTHWADCIY")
FAMILIARI = FAMIGLIA | set("RKP")
NON_FAMILIARI = set("OESU")
PLURALI = set("246")
NEGATIVE = {"AN", "AP", "SD", "CO"}
FISICHE = set("5678")
CORPOREE = set("56")
TORSO_ANATOMIA = {"BT", "BA", "BS"}

#: (nome, gruppo) nell'ordine delle pagine di Domhoff
INDICI = [
    ("maschi_pct", "personaggi"), ("familiarita_pct", "personaggi"), ("amici_pct", "personaggi"),
    ("famiglia_pct", "personaggi"), ("gruppi_pct", "personaggi"), ("animali_pct", "personaggi"),
    ("aggr_amic_pct", "interazioni"), ("befriender_pct", "interazioni"),
    ("aggressore_pct", "interazioni"), ("vittima_pct", "interazioni"),
    ("aggr_fisica_pct", "interazioni"),
    ("a_c", "rapporti"), ("f_c", "rapporti"), ("s_c", "rapporti"),
    ("interni_pct", "ambientazioni"), ("ambient_familiari_pct", "ambientazioni"),
    ("autonegativita_pct", "se'"), ("successo_pct", "se'"), ("sfortune_corporee_pct", "se'"),
    ("torso_anatomia_pct", "se'"), ("emozioni_negative_pct", "se'"),
    ("sogni_aggressione", "almeno uno"), ("sogni_amicizia", "almeno uno"),
    ("sogni_sessualita", "almeno uno"), ("sogni_sfortuna", "almeno uno"),
    ("sogni_buona_sorte", "almeno uno"), ("sogni_successo", "almeno uno"),
    ("sogni_fallimento", "almeno uno"), ("sogni_striving", "almeno uno"),
]

#: norme pubblicate, uomini e donne (Domhoff, Norms/main.html e pagine per
#: categoria). Le tre ricavate dalle frequenze sono segnate a fianco
NORME = {
    "M": {"maschi_pct": .67, "familiarita_pct": .45, "amici_pct": .31,
          "famiglia_pct": 130 / 1108,   # (105 + 25) / 1108 umani, ricavata
          "gruppi_pct": 347 / 1108,     # ricavata
          "animali_pct": .06, "aggr_amic_pct": .59, "befriender_pct": .50,
          "aggressore_pct": .40, "vittima_pct": .60, "aggr_fisica_pct": .50,
          "a_c": .34, "f_c": .21, "s_c": .06, "interni_pct": .48, "ambient_familiari_pct": .62,
          # (154 + 146 + 69) / (154 + 146 + 69 + 101 + 27 + 72), ricavata
          "autonegativita_pct": 369 / 569,
          "successo_pct": .51, "sfortune_corporee_pct": .29, "torso_anatomia_pct": .31,
          "emozioni_negative_pct": .80, "sogni_aggressione": .47, "sogni_amicizia": .38,
          "sogni_sessualita": .12, "sogni_sfortuna": .36, "sogni_buona_sorte": .06,
          "sogni_successo": .15, "sogni_fallimento": .15},
    "F": {"maschi_pct": .48, "familiarita_pct": .58, "amici_pct": .37,
          "famiglia_pct": 263 / 1363,   # (201 + 62) / 1363, ricavata
          "gruppi_pct": 383 / 1363,     # ricavata
          "animali_pct": .04, "aggr_amic_pct": .51, "befriender_pct": .49,
          "aggressore_pct": .33, "vittima_pct": .67, "aggr_fisica_pct": .34,
          "a_c": .24, "f_c": .22, "s_c": .01, "interni_pct": .61, "ambient_familiari_pct": .79,
          # (155 + 139 + 45) / (155 + 139 + 45 + 119 + 23 + 33), ricavata
          "autonegativita_pct": 339 / 514,
          "successo_pct": .42, "sfortune_corporee_pct": .35, "torso_anatomia_pct": .20,
          "emozioni_negative_pct": .80, "sogni_aggressione": .44, "sogni_amicizia": .42,
          "sogni_sessualita": .04, "sogni_sfortuna": .33, "sogni_buona_sorte": .06,
          "sogni_successo": .08, "sogni_fallimento": .10},
}

#: il sesso dei sognatori, dai metadati di DreamBank (`data/raw/dreambank_coded.xml`)
SESSO = {
    "Barb Sanders: baseline": "F", "Bea 1: a high school student": "F",
    "Emma: 48 years of dreams": "F", "Hall/VdC Norms: Female": "F", "Hall/VdC Norms: Male": "M",
}
#: Ed escluso: un solo personaggio in tutti i sogni (F1)
SOGNATORI = tuple(SESSO)

#: le fasce di Domhoff & Schneider (1999)
FASCE = ((0.20, "piccola"), (0.40, "media"), (math.inf, "grande"))


def _rapporto(num, den):
    return num / den if den else None


def _ha_d(attore):
    return DREAMER in split_actor(attore)


def indici(sogni) -> dict[str, float | None]:
    """I 29 indici su una sequenza di `(codici, is_9_cat)`, dove `codici` e'
    `{categoria: [codice, ...]}`. Un indice con denominatore zero, o che usa una
    categoria non annotata in nessuno dei sogni, vale None.

    Un codice non parsabile non entra in nessun conteggio: un indice si legge
    solo da codici che dicono qualcosa."""
    c = dict.fromkeys(("umani", "personaggi", "animali", "maschi", "femmine", "familiari",
                       "non_familiari", "amici", "famiglia", "plurali",
                       "aggr", "aggr_d", "aggr_fisiche", "d_aggressore", "d_vittima",
                       "amic", "amic_d", "d_befriender", "d_befriended", "sex",
                       "interni", "esterni", "set_f", "set_u", "mf", "mf_d", "mf_corporee",
                       "gf_d", "succ_d", "fail_d", "corpo", "torso", "emot", "emot_neg",
                       "sogni", "sogni_13", "s_agg", "s_fri", "s_sex", "s_mf", "s_gf",
                       "s_succ", "s_fail", "s_striving"), 0)
    for codici, is9 in sogni:
        c["sogni"] += 1
        c["sogni_13"] += not is9
        val = {k: [x for x in (parse(k, r) for r in (v or [])) if x.valid] for k, v in codici.items()}
        for p in val.get("char", []):
            c["personaggi"] += 1
            if p.component("gender") is None:   # animali e creature
                c["animali"] += p.raw.strip().endswith("ANI")
                continue
            c["umani"] += 1
            c["maschi"] += p.component("gender") == "M"
            c["femmine"] += p.component("gender") == "F"
            ident = p.component("identity")
            c["familiari"] += ident in FAMILIARI
            c["non_familiari"] += ident in NON_FAMILIARI
            c["amici"] += ident == "K"
            c["famiglia"] += ident in FAMIGLIA or ident == "R"
            c["plurali"] += p.component("count") in PLURALI
        for cat, tot, d_inv in (("agg", "aggr", "aggr_d"), ("fri", "amic", "amic_d"), ("sex", "sex", None)):
            for p in val.get(cat, []):
                c[tot] += 1
                ini, rec, sym = p.component("initiator"), p.component("recipient"), p.component("symbol")
                if d_inv and (_ha_d(ini) or _ha_d(rec)):
                    c[d_inv] += 1
                if cat == "agg":
                    c["aggr_fisiche"] += p.component("subclass") in FISICHE
                # aggressore, vittima e befriender contano solo le interazioni
                # dirette: reciproche e mutue no, come nelle tabelle delle norme
                if sym == ">" and cat in ("agg", "fri"):
                    ruoli = ("d_aggressore", "d_vittima") if cat == "agg" else ("d_befriender", "d_befriended")
                    c[ruoli[0]] += _ha_d(ini)
                    c[ruoli[1]] += _ha_d(rec)
        for p in val.get("set", []):
            c["interni"] += p.component("location") == "I"
            c["esterni"] += p.component("location") == "O"
            c["set_f"] += p.component("familiarity") == "F"
            c["set_u"] += p.component("familiarity") == "U"
        for p in val.get("mf", []):
            c["mf"] += 1
            c["mf_d"] += _ha_d(p.component("character"))
            c["mf_corporee"] += p.component("subclass") in CORPOREE
        for cat, k in (("gf", "gf_d"), ("succ", "succ_d"), ("fail", "fail_d")):
            c[k] += sum(_ha_d(p.component("character")) for p in val.get(cat, []))
        for p in val.get("obj", []):
            c["corpo"] += p.raw.strip().startswith("B")
            c["torso"] += p.raw.strip() in TORSO_ANATOMIA
        for p in val.get("emot", []):
            c["emot"] += 1
            c["emot_neg"] += p.component("emotion") in NEGATIVE
        for cat, k in (("agg", "s_agg"), ("fri", "s_fri"), ("sex", "s_sex"), ("mf", "s_mf"),
                       ("gf", "s_gf"), ("succ", "s_succ"), ("fail", "s_fail")):
            c[k] += bool(val.get(cat))
        c["s_striving"] += bool(val.get("succ") or val.get("fail"))

    neg = c["d_vittima"] + c["mf_d"] + c["fail_d"]
    pos = c["d_befriended"] + c["gf_d"] + c["succ_d"]
    n = c["sogni"]
    return {
        "maschi_pct": _rapporto(c["maschi"], c["maschi"] + c["femmine"]),
        "familiarita_pct": _rapporto(c["familiari"], c["familiari"] + c["non_familiari"]),
        "amici_pct": _rapporto(c["amici"], c["umani"]),
        "famiglia_pct": _rapporto(c["famiglia"], c["umani"]),
        "gruppi_pct": _rapporto(c["plurali"], c["umani"]),
        "animali_pct": _rapporto(c["animali"], c["personaggi"]),
        "aggr_amic_pct": _rapporto(c["aggr_d"], c["aggr_d"] + c["amic_d"]),
        "befriender_pct": _rapporto(c["d_befriender"], c["d_befriender"] + c["d_befriended"]),
        "aggressore_pct": _rapporto(c["d_aggressore"], c["d_aggressore"] + c["d_vittima"]),
        "vittima_pct": _rapporto(c["d_vittima"], c["d_aggressore"] + c["d_vittima"]),
        "aggr_fisica_pct": _rapporto(c["aggr_fisiche"], c["aggr"]),
        "a_c": _rapporto(c["aggr"], c["personaggi"]),
        "f_c": _rapporto(c["amic"], c["personaggi"]),
        "s_c": _rapporto(c["sex"], c["personaggi"]),
        # ambientazioni e oggetti esistono solo nei sogni a 13 categorie
        "interni_pct": _rapporto(c["interni"], c["interni"] + c["esterni"]) if c["sogni_13"] else None,
        "ambient_familiari_pct": _rapporto(c["set_f"], c["set_f"] + c["set_u"]) if c["sogni_13"] else None,
        "autonegativita_pct": _rapporto(neg, neg + pos),
        "successo_pct": _rapporto(c["succ_d"], c["succ_d"] + c["fail_d"]),
        "sfortune_corporee_pct": _rapporto(c["mf_corporee"], c["mf"]),
        "torso_anatomia_pct": _rapporto(c["torso"], c["corpo"]) if c["sogni_13"] else None,
        "emozioni_negative_pct": _rapporto(c["emot_neg"], c["emot"]),
        "sogni_aggressione": _rapporto(c["s_agg"], n), "sogni_amicizia": _rapporto(c["s_fri"], n),
        "sogni_sessualita": _rapporto(c["s_sex"], n), "sogni_sfortuna": _rapporto(c["s_mf"], n),
        "sogni_buona_sorte": _rapporto(c["s_gf"], n), "sogni_successo": _rapporto(c["s_succ"], n),
        "sogni_fallimento": _rapporto(c["s_fail"], n), "sogni_striving": _rapporto(c["s_striving"], n),
    }


def h(p1, p2):
    """La *h* di Cohen fra due proporzioni: 2 arcsin sqrt(p1) - 2 arcsin sqrt(p2).
    None fuori da [0, 1]: gli indici per personaggio possono superare 1, e li'
    l'arcoseno non e' definito."""
    if p1 is None or p2 is None or not (0 <= p1 <= 1 and 0 <= p2 <= 1):
        return None
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def fascia(x):
    if x is None:
        return None
    return next(nome for soglia, nome in FASCE if abs(x) <= soglia)


def lettura(valore, norma):
    """Cio' che il resoconto direbbe di un indice: (direzione, fascia). Una
    differenza piccola non ha direzione da riportare."""
    d = h(valore, norma)
    if d is None:
        return None
    f = fascia(d)
    return ("=" if f == "piccola" else "+" if d > 0 else "-", f)


def confronta(gold, pred, sesso):
    """Per ogni indice: valori gold e predetto, *h* fra i due, e se il resoconto
    dice la stessa cosa rispetto alle norme. `gold` e `pred` vengono da `indici`."""
    norme = NORME[sesso]
    righe = {}
    for nome, _ in INDICI:
        g, p, n = gold.get(nome), pred.get(nome), norme.get(nome)
        lg, lp = (lettura(g, n), lettura(p, n)) if n is not None else (None, None)
        righe[nome] = {"gold": g, "pred": p, "norma": n, "h_pred_gold": h(p, g),
                       "lettura_gold": lg, "lettura_pred": lp,
                       "stessa_lettura": None if lg is None or lp is None else lg == lp}
    return righe


def quota_accordo(righe):
    """La quota di indici, fra quelli confrontabili con le norme, su cui il
    resoconto dai codici predetti dice la stessa cosa di quello dal gold."""
    v = [r["stessa_lettura"] for r in righe.values() if r["stessa_lettura"] is not None]
    return (sum(v) / len(v), len(v)) if v else (None, 0)
