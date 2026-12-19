"""Le ore di GPU di ogni esperimento, dalle storie dei run -> reports/compute_report.md.

Le checklist di pubblicazione (NeurIPS, ACL) chiedono il calcolo speso per esperimento e il
tipo di scheda. Ogni run registra minuti e scheda per epoca: qui si sommano, senza nuove
misure. Restano fuori, e il report lo dice, i job che non scrivono una storia: la
pseudo-etichettatura, la generazione finale, la XAI, gli smoke test e le latenze.
"""

import json
import re
from collections import defaultdict

from hvdc.paths import REPORTS, RESULTS

REPORT = REPORTS / "compute_report.md"
MODELLI = ("gemma3", "t5gemma2", "gemma4")

#: (esperimento, regola sul percorso relativo a results/), in ordine: vince la prima
ESPERIMENTI = (
    ("TAPT (Sessione 12)", re.compile(r"^tapt/")),
    ("Griglia v1, primo giro senza clipping (scartato)", re.compile(r"^finetune/giro1_senza_clipping/")),
    ("Cross-validation (5 fold)", re.compile(r"^finetune/cv/")),
    ("Semi in piu', v1 col TAPT", re.compile(r"^finetune/semi/storia_\w+?_tapt_")),
    ("Semi in piu', v1 senza TAPT", re.compile(r"^finetune/semi/storia_\w+?_base_")),
    ("Griglia B, v1 col TAPT", re.compile(r"^finetune/storia_\w+?_tapt_")),
    ("Griglia B, v1 senza TAPT (ablazione)", re.compile(r"^finetune/storia_\w+?_base_")),
    ("Pilota della v2", re.compile(r"^selftrain/storia_")),
    ("Griglia B, v2", re.compile(r"^selftrain/griglia/")),
    ("Semi in piu', v2", re.compile(r"^selftrain/semi/")),
)


def esperimento(relativo):
    return next((nome for nome, r in ESPERIMENTI if r.search(relativo)), None)


def modello(nome_file):
    return next((m for m in MODELLI if f"_{m}_" in f"_{nome_file}"), None)


def ore(storia):
    """Le ore di un run: minuti per epoca (fine-tuning) o secondi per epoca (TAPT).

    Nel TAPT le frazioni della prima epoca sono progressive dentro l'epoca 1, che le
    contiene tutte: contano solo le epoche intere.
    """
    totale = 0.0
    for v in storia:
        if "minuti" in v:
            totale += float(v["minuti"] or 0) / 60
        elif "secondi" in v and float(v["epoca"]).is_integer():
            totale += float(v["secondi"] or 0) / 3600
    return totale


def raccogli(radice=RESULTS):
    """{(esperimento, modello): {"ore", "run", "schede"}} da tutte le storie."""
    out = defaultdict(lambda: {"ore": 0.0, "run": 0, "schede": set()})
    for f in sorted(radice.rglob("storia_*.json")):
        relativo = f.relative_to(radice).as_posix()
        e = esperimento(relativo)
        storia = json.loads(f.read_text(encoding="utf-8"))
        if e is None or not isinstance(storia, list):
            continue
        voce = out[(e, modello(f.name))]
        voce["ore"] += ore(storia)
        voce["run"] += 1
        voce["schede"] |= {v["scheda"] for v in storia if v.get("scheda")}
    return dict(out)


def tabella(dati):
    righe = ["| esperimento | modello | run | ore GPU | scheda |", "|---|---|---|---|---|"]
    ordine = [nome for nome, _ in ESPERIMENTI]
    per_modello, schede = defaultdict(float), set()
    for (e, m), v in sorted(dati.items(), key=lambda x: (ordine.index(x[0][0]),
                                                         MODELLI.index(x[0][1]) if x[0][1] in MODELLI else 9)):
        righe.append(f"| {e} | {m or '—'} | {v['run']} | {v['ore']:.1f} | {', '.join(sorted(v['schede'])) or '—'} |")
        per_modello[m] += v["ore"]
        schede |= v["schede"]
    totale = sum(per_modello.values())
    righe.append(f"| **totale** | | {sum(v['run'] for v in dati.values())} | **{totale:.1f}** | "
                 f"{', '.join(sorted(schede))} |")
    return "\n".join(righe), per_modello, totale


def main():
    dati = raccogli()
    tab, per_modello, totale = tabella(dati)
    testo = f"""# Calcolo speso

Generato da `python run.py compute report`. Ore di GPU sommate dalle storie dei run in
`results/`, epoca per epoca, generazione sul dev compresa (e' dentro i minuti di ogni
epoca). Tutti i run su una scheda sola.

{tab}

**Per modello:** {", ".join(f"{m} {per_modello.get(m, 0):.1f} h" for m in MODELLI)}; totale
{totale:.1f} ore, {totale / 24:.1f} giorni-GPU.

**Non contati**, perche' non scrivono una storia: pseudo-etichettatura del silver,
generazione finale sui fold, XAI, smoke test, latenze, confronto vincolato contro libero
(dentro il job della scelta, fuori dalle epoche). Sono una parte minore, ma il totale e' un
limite inferiore.
"""
    REPORT.write_bytes(testo.encode("utf-8"))
    print(f"report in {REPORT}")


if __name__ == "__main__":
    main()
