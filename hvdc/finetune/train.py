"""Fine-tuning supervisionato sul gold: Teacher v1 (Sessione 13).

Insegna le regole HVdC dagli esempi certificati da esperti. Produce il modello
che alla Sessione 15 fara' da insegnante per la pseudo-etichettatura.

Cosa e' gia' deciso altrove, e non si riapre qui:

- **formato di prompt e bersaglio** congelato in `hvdc/prompt.py`, identico ai
  tre modelli, con lo scope dichiarato e la loss mascherata sulla completion;
- **due schemi di uscita** 9/13, in `hvdc/finetune/schema.py`, verificati contro
  ogni codice gold di train e dev;
- **adapter sul solo ramo linguistico** ([F14]), NF4 con compute bf16 ([F13]),
  finestra 1024: tutto riusato da `hvdc/tapt/train.py`, perche' una seconda
  copia di quelle regole divergerebbe;
- **niente curriculum**, tolto prima di scriverlo: la ragione sta in
  `hvdc/finetune/data.py`.

Cosa si decide qui:

- **selezione del checkpoint per Macro F1 su dev**, a ogni epoca, sul dev
  **intero**. La loss non e' la metrica della tesi, e un sottoinsieme non
  reggerebbe: `gf` ha 14 positivi nel dev intero ([F17]), e ridurli renderebbe
  la selezione un sorteggio;
- **generazione libera per selezionare**, e un confronto vincolato contro libero
  una volta sola sul checkpoint scelto. La Sessione 8 aveva stabilito che il
  vincolo e' praticabile; se aiuti l'accuratezza e' un'altra domanda, e si
  risponde qui;
- **la griglia B degli iperparametri** (`LR_GRIGLIA`, `RANK_GRIGLIA`), con le
  regole di scelta in `hvdc/finetune/griglia.py`.
"""

import json
import os
import time

from hvdc.config import SEED
from hvdc.paths import CHECKPOINTS, GOLD_CSV, RESULTS
from hvdc.salvataggi import scrivi_json
from hvdc.tapt.train import (
    carica, e_seq2seq, prepara_peft, scheda,
)

#: iperparametri di partenza, identici per i tre modelli o RQ2 confronta altro.
#: r e alpha sono gli stessi del TAPT, cosi' fra pre-training e fine-tuning non
#: si aggiunge una seconda differenza oltre a quella che ci interessa.
LORA_R = 16
LORA_ALPHA = 32
LR = 1e-4
BATCH = 4
ACCUMULO = 4          # batch effettivo 16
EPOCHE_MAX = 8

#: la griglia B, fissata il 2026-10-26 prima di qualunque run (knowledge_base
#: §9, punto 7). Fase 1: i learning rate, a r 16. Fase 2: r 64 al learning rate
#: migliore di ciascun modello. alpha = 2r: la scala dell'adapter resta la
#: stessa, e il learning rate conserva il suo significato fra i rank.
LR_GRIGLIA = (2e-4, 1e-4, 5e-5, 2.5e-5)
RANK_GRIGLIA = (16, 64)

#: come nel TAPT: un run col massimo all'ultima epoca continua un'epoca alla
#: volta finche' la curva scende, fino al tetto, uguale per tutti.
EPOCHE_TETTO = 15

#: stabilita', aggiunta il 2026-10-27 e uguale per tutti (secondo giro della
#: griglia). Nel primo giro, senza, Gemma 4 a 2e-4 e 4e-4 e T5Gemma 2 a 4e-4
#: sono collassati -- perdita da 0,2 a 3,8 in un'epoca, nessuna uscita
#: leggibile -- e Gemma 3 no: un'instabilita' che colpisce le architetture in
#: modo diverso entra dentro RQ2. Il clipping a 1,0 e' il default del Trainer
#: di HuggingFace. Il warmup e' lineare sul 5 % dei passi di `EPOCHE_MAX`
#: epoche, poi il learning rate resta costante: cosi' l'estensione delle
#: epoche resta esatta.
CLIP = 1.0
WARMUP_QUOTA = 0.05

#: i semi della variabilita' fra run, decisi il 2026-10-28: le configurazioni
#: scelte si riaddestrano con cinque semi, `SEED` piu' questi, e si riporta media
#: e deviazione standard, mai il seme migliore. Lontani fra loro perche' ordine
#: dei lotti e dropout usano `seme + epoca`: con semi consecutivi l'epoca 2 di
#: un run avrebbe lo stesso ordine dell'epoca 1 del successivo.
SEMI_EXTRA = (1000, 2000, 3000, 4000)


def alpha_di(r):
    return 2 * r


def condizione(da_tapt):
    return "tapt" if da_tapt else "base"


def _suffisso(seme):
    # il seme di sempre non ha suffisso: i percorsi dei run gia' fatti restano
    # quelli
    return "" if seme == SEED else f"_s{seme}"


def percorso(chiave, da_tapt=True, lr=LR, r=LORA_R, epoca=None, seme=SEED):
    """`<chiave>_v1/<tapt|base>/lr..._r..[_sN]/[epocaN]`: una cartella per run.

    Il TAPT si/no sta nel percorso: prima un run dell'ablazione avrebbe scritto
    sopra il v1 vero (roadmap, Sessione 14).
    """
    from hvdc.tapt.train import nome_lr

    base = (CHECKPOINTS / f"{chiave}_v1" / condizione(da_tapt)
            / f"{nome_lr(lr)}_r{r}{_suffisso(seme)}")
    return base if epoca is None else base / f"epoca{epoca}"


def percorso_storia(chiave, da_tapt, lr, r, seme=SEED):
    """La storia di un run accanto ai risultati, non solo accanto ai checkpoint
    -- che restano sul cluster. Quelle degli altri semi in `semi/`: la griglia
    legge solo le storie del seme di sempre, e un run ripetuto non e' un punto
    nuovo della griglia."""
    from hvdc.tapt.train import nome_lr

    cartella = RESULTS / "finetune" / ("semi" if seme != SEED else "")
    return (cartella / f"storia_{chiave}_{condizione(da_tapt)}_{nome_lr(lr)}_r{r}"
            f"{_suffisso(seme)}.json")


def carica_fold(nome):
    """Il gold ristretto a un fold. Il test resta chiuso: `load_split` solleva."""
    import pandas as pd

    from hvdc.data.split import load_split

    gold = pd.read_csv(GOLD_CSV)
    ids = set(load_split(nome))
    return gold[gold.dream_id.isin(ids)].reset_index(drop=True)


def _completa(cartella):
    """Un'epoca conta come fatta solo se tutto cio' che serve a riprenderla c'e'."""
    return all((cartella / f).exists() for f in
               ("adapter_model.safetensors", "ottimizzatore.pt", "storia.json"))


def ultima_epoca_completa(radice):
    # fino al tetto: un run esteso ha epoche oltre quelle chieste
    for epoca in range(EPOCHE_TETTO, 0, -1):
        if _completa(radice / f"epoca{epoca}"):
            return epoca
    return 0


def migliore(storia):
    """L'epoca con la Macro F1 su dev piu' alta. A parita', la prima. Le epoche
    non valutate (la cross-validation valuta solo l'ultima) non concorrono."""
    valutate = [v for v in storia if v.get("macro_f1_dev") is not None]
    if not valutate:
        return None
    return max(valutate, key=lambda v: (v["macro_f1_dev"], -v["epoca"]))["epoca"]


def addestra(chiave, da_tapt=True, lr=LR, r=LORA_R, epoche=EPOCHE_MAX,
             batch=BATCH, accumulo=ACCUMULO, device="cuda", limite=None,
             radice=None, riprendi=False, estendi=False, seme=SEED,
             dati=None, valuta_da=1, inizia_da=None):
    """Il ciclo. Un checkpoint per epoca, si tiene il migliore su dev.

    `da_tapt=False` parte dal modello base saltando il pre-training: e'
    l'ablazione della Sessione 14, e il percorso di codice deve essere lo stesso
    o si confronterebbero due cose diverse invece che due condizioni.

    `riprendi` riparte dall'ultima epoca completa: un job fermato dal limite
    delle 24 ore perde al piu' l'epoca in corso. La ripresa e' esatta, perche'
    ordine dei lotti e dropout hanno un seme per epoca e l'ottimizzatore e'
    salvato con l'adapter.

    `estendi`: finite le `epoche`, si continua un'epoca alla volta finche' il
    massimo cade sull'ultima, fino a `EPOCHE_TETTO`. Col learning rate
    costante, continuare equivale ad aver chiesto piu' epoche dall'inizio.

    Le predizioni sul dev di ogni epoca restano accanto al checkpoint: la
    Sessione 14 ha bisogno della F1 per categoria e degli errori, e rigenerarle
    costerebbe quanto la valutazione stessa.

    `limite` tronca il train: serve allo smoke, e un run con `limite` impostato
    non deve finire in un report.

    `seme` governa ordine dei lotti e dropout. Per gli altri semi governa anche
    l'init di LoRA, che col seme di sempre resta quello che i run della
    Sessione 13 hanno avuto (vedi `seme_init`).

    `dati`: (train, valutazione) al posto dei fold train e dev, per la
    cross-validation; `valuta_da`: la prima epoca su cui generare. La
    cross-validation addestra per un numero fisso di epoche e valuta solo
    l'ultima: scegliere l'epoca sul fold tenuto fuori userebbe gli stessi sogni
    per scegliere e per misurare.

    `inizia_da`: la cartella di un adapter da cui partire invece che da zero,
    con ottimizzatore e warmup nuovi. Serve alla seconda fase della v2 in due
    fasi (Sessione 16), che continua sul gold l'adapter addestrato sul silver.
    """
    import torch

    from hvdc.finetune import data as D
    from hvdc.finetune.generate import genera, quanti_non_parsati, valuta
    from hvdc.tapt.data import inizio_decoder

    radice = radice or percorso(chiave, da_tapt, lr, r, seme=seme)
    modello, tok = carica(chiave, da_tapt=da_tapt)
    iniziale = seme_init(seme)
    if iniziale is not None:
        torch.manual_seed(iniziale)
    modello, rami = prepara_peft(chiave, modello, r=r, alpha=alpha_di(r))
    if sum(v for k, v in rami.items() if k != "linguaggio"):
        raise RuntimeError(f"adapter fuori dal ramo linguistico: {rami} (F14)")
    if inizia_da is not None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(
            modello, load_file(str(inizia_da / "adapter_model.safetensors")))

    train, dev = dati if dati is not None else (carica_fold("train"), carica_fold("dev"))
    if limite:
        train = train.head(limite)
    esempi = D.costruisci_tutti(train, tok)
    pad = tok.pad_token_id or 0
    inizio = inizio_decoder(tok, getattr(modello, "config", None)) if e_seq2seq(chiave) else None

    parametri = [p for p in modello.parameters() if p.requires_grad]
    ottimizzatore = torch.optim.AdamW(parametri, lr=lr)
    n_lotti = len(list(D.lotti_per_uscita(esempi, batch, mescola_seed=seme)))
    passi_per_epoca = -(-n_lotti // accumulo)
    warmup = max(1, round(WARMUP_QUOTA * EPOCHE_MAX * passi_per_epoca))

    def passo_ottimizzatore(passo):
        """Clipping, poi il learning rate del passo, poi il passo. Restituisce
        la norma del gradiente prima del clipping: e' la misura che dice se i
        collassi erano davvero aggiornamenti troppo grandi."""
        norma = float(torch.nn.utils.clip_grad_norm_(parametri, CLIP))
        for g in ottimizzatore.param_groups:
            g["lr"] = lr * min(1.0, (passo + 1) / warmup)
        ottimizzatore.step()
        ottimizzatore.zero_grad()
        return norma

    storia, prima = [], 0
    if riprendi:
        prima = ultima_epoca_completa(radice)
        if prima:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            cartella = radice / f"epoca{prima}"
            set_peft_model_state_dict(
                modello, load_file(str(cartella / "adapter_model.safetensors")))
            ottimizzatore.load_state_dict(
                torch.load(cartella / "ottimizzatore.pt", map_location=device))
            storia = json.loads((cartella / "storia.json").read_text(encoding="utf-8"))
            print(f"  ripreso dopo l'epoca {prima}")

    gold_dev = dev.set_index("dream_id")
    epoca = prima
    while True:
        epoca += 1
        if epoca > epoche:
            if not (estendi and epoca <= EPOCHE_TETTO
                    and migliore(storia) == epoca - 1):
                break
            print(f"  il massimo e' all'ultima epoca ({epoca - 1}): si continua")
        modello.train()
        # il dropout di LoRA e' casuale: un seme per epoca rende esatta la ripresa
        torch.manual_seed(seme + epoca)
        inizio_t, perdita_tot, passi = time.time(), 0.0, 0
        # il contatore globale dei passi, ricostruito: un run ripreso deve
        # sapere dov'e' nel warmup senza averlo salvato
        passo = (epoca - 1) * passi_per_epoca
        norme = []
        for n, indici in enumerate(D.lotti_per_uscita(esempi, batch,
                                                      mescola_seed=seme + epoca)):
            gruppo = [esempi[i] for i in indici]
            lotto = (D.collaziona_seq2seq(gruppo, pad, inizio) if e_seq2seq(chiave)
                     else D.collaziona_causale(gruppo, pad))
            lotto = {k: v.to(device) for k, v in lotto.items()}
            if "pesi" in lotto:   # un lotto col silver: la loss pesata per categoria
                pesi, etichette = lotto.pop("pesi"), lotto.pop("labels")
                perdita = D.perdita_pesata(modello(**lotto).logits, etichette, pesi,
                                           e_seq2seq(chiave)) / accumulo
            else:
                perdita = modello(**lotto).loss / accumulo
            perdita.backward()
            perdita_tot += perdita.item() * accumulo
            passi += 1
            if (n + 1) % accumulo == 0:
                norme.append(passo_ottimizzatore(passo))
                passo += 1
        # solo se resta un gradiente accumulato: prima il passo di fine epoca
        # c'era sempre, e su gradienti azzerati AdamW sposta comunque i pesi
        # col momento
        if n_lotti % accumulo:
            norme.append(passo_ottimizzatore(passo))
        minuti_train = (time.time() - inizio_t) / 60

        esiti, ev = None, None
        if epoca >= valuta_da:
            esiti = genera(modello, tok, dev.to_dict("records"), vincolato=False,
                           device=device)
            ev = valuta(esiti, gold_dev)
        voce = {
            "epoca": epoca,
            "perdita": perdita_tot / max(passi, 1),
            "macro_f1_dev": ev.macro_f1 if ev else None,
            "micro_f1_dev": ev.overall.f1 if ev else None,
            "f1_per_categoria": {c: prf.f1 for c, prf in ev.per_category.items()} if ev else None,
            "non_parsati": quanti_non_parsati(esiti) if esiti is not None else None,
            "norma_grad_max": max(norme) if norme else None,
            "minuti_train": round(minuti_train, 1),
            "minuti": round((time.time() - inizio_t) / 60, 1),
            "scheda": scheda(),
            "seme": seme,
        }
        storia.append(voce)

        # storia e ottimizzatore per ultimi: la loro presenza e' cio' che fa
        # contare l'epoca come completa alla ripresa
        cartella = radice / f"epoca{epoca}"
        modello.save_pretrained(cartella)
        if esiti is not None:
            scrivi_json(cartella / "predizioni_dev.json",
                        [{"dream_id": d, "codici": c, "is_9": n9, "grezzo": g}
                         for d, c, n9, g in esiti], ensure_ascii=False)
        # anche l'ottimizzatore su un temporaneo: troncato, renderebbe "completa"
        # un'epoca che la ripresa non sa caricare
        temporaneo = cartella / ".ottimizzatore.pt.tmp"
        torch.save(ottimizzatore.state_dict(), temporaneo)
        os.replace(temporaneo, cartella / "ottimizzatore.pt")
        scrivi_json(cartella / "storia.json", storia, indent=2, ensure_ascii=False)
        valutata = (f"Macro F1 dev {voce['macro_f1_dev']:.4f}, "
                    f"non parsati {voce['non_parsati']}/{len(dev)}, " if ev else "non valutata, ")
        print(f"  epoca {epoca}: perdita {voce['perdita']:.4f}, {valutata}"
              f"{voce['minuti_train']} min di train, {voce['minuti']} in tutto")

    return {"storia": storia, "epoca_migliore": migliore(storia),
            "da_tapt": da_tapt, "lr": lr, "r": r, "limite": limite,
            "seme": seme, "scheda": scheda()}


def seme_init(seme):
    """Il seme da fissare prima di creare gli adapter, o None per non toccarlo.

    Nessun run della Sessione 13 fissa un seme prima di `prepara_peft`: l'init di
    LoRA viene dal generatore di torch come lo trova il processo. Col seme di
    sempre si lascia cosi', e quei run restano esattamente ripetibili; gli altri
    semi lo fissano, o cinque run differirebbero per ordine e dropout ma
    partirebbero tutti dagli stessi adapter, e la variabilita' misurata ne
    uscirebbe ridotta.
    """
    return None if seme == SEED else seme


def confronta_vincolo(chiave, epoca, da_tapt=True, lr=LR, r=LORA_R, device="cuda"):
    """Vincolato contro libero, sullo stesso checkpoint e sugli stessi sogni.

    La domanda lasciata aperta dalla Sessione 8. Una volta per modello, sul
    checkpoint scelto: farlo a ogni epoca risponderebbe alla stessa domanda
    quindici volte, su modelli intermedi che non useremo.
    """
    from peft import PeftModel

    from hvdc.finetune.generate import genera, quanti_non_parsati, valuta

    # da_tapt esplicito: prima caricava sempre i pesi col TAPT, anche per un
    # checkpoint dell'ablazione addestrato senza
    modello, tok = carica(chiave, da_tapt=da_tapt)
    modello = PeftModel.from_pretrained(modello, percorso(chiave, da_tapt, lr, r, epoca))
    dev = carica_fold("dev")
    gold_dev = dev.set_index("dream_id")

    esito = {}
    for nome, vincolato in (("libero", False), ("vincolato", True)):
        e = genera(modello, tok, dev.to_dict("records"), vincolato=vincolato,
                   device=device)
        ev = valuta(e, gold_dev)
        esito[nome] = {"macro_f1": ev.macro_f1, "micro_f1": ev.overall.f1,
                       "non_parsati": quanti_non_parsati(e)}
        print(f"  {nome:<10} Macro F1 {esito[nome]['macro_f1']:.4f}, "
              f"non parsati {esito[nome]['non_parsati']}/{len(dev)}")
    esito["delta_macro_f1"] = esito["vincolato"]["macro_f1"] - esito["libero"]["macro_f1"]
    return esito


def registra(chiave, misure, suffisso=""):
    """Accumula per modello in un file solo, senza perdere gli altri."""
    percorso_file = RESULTS / "finetune" / "dev_metrics.json"
    percorso_file.parent.mkdir(parents=True, exist_ok=True)
    tutto = {}
    if percorso_file.exists():
        tutto = json.loads(percorso_file.read_text(encoding="utf-8"))
    tutto[chiave + suffisso] = {**misure, "quando": time.strftime("%Y-%m-%d %H:%M")}
    scrivi_json(percorso_file, tutto, indent=2, ensure_ascii=False)
    return tutto
