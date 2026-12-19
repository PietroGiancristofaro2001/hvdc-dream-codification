"""Perplessita' sull'hold-out del silver, prima e dopo il TAPT.

Che cosa misura. La perplessita' e' quanto il modello si stupisce leggendo un
testo: bassa vuol dire che sa piu' o meno cosa viene dopo. Se il pre-training
ha davvero adattato il modello allo stile di DreamBank, deve scendere sui sogni
dell'hold-out -- che il modello non ha mai visto (`hvdc/tapt/holdout.py`).

Che cosa non e' confrontabile. Gemma 3 e Gemma 4 si possono confrontare fra
loro: stesso obiettivo, e il tokenizer e' letteralmente lo stesso ([F15]). La
perplessita' di T5Gemma 2 non e' confrontabile con nessuna delle due, perche'
la span corruption misura un'altra cosa: ricostruire pezzi nascosti non e'
predire il token successivo. Per il T5 l'unico confronto lecito e' prima contro
dopo, dentro lo stesso modello.

Due dettagli che, sbagliati, non fanno rumore:

1. **La perplessita' e' a livello di corpus**, cioe' `exp(somma delle NLL /
   numero di token)`, non la media delle perplessita' per sogno. Le due
   differiscono, e la seconda pesa un sogno da venti token quanto uno da
   ottocento. E' la stessa scelta gia' fatta per la Macro F1, e per la stessa
   ragione.
2. **Nella misura, il mascheramento della span corruption e' fisso per sogno.**
   E' casuale per costruzione: se il "prima" e il "dopo" usassero maschere
   diverse, una parte della differenza misurata verrebbe dal sorteggio invece
   che dal pre-training. Nell'addestramento invece la maschera cambia a ogni
   epoca (`seme_del_sogno(..., epoca)`): fissa anche li', il T5 ricostruirebbe
   per cinque epoche lo stesso 15 % di ogni sogno, mentre i due Gemma imparano
   da tutti i token a ogni epoca.
3. **Per il T5 si contano solo i token del testo nascosto**, non le sentinelle
   che li introducono nel bersaglio. L'ordine delle sentinelle e' prevedibile
   per costruzione: contarle abbasserebbe la perplessita' senza dire nulla
   sull'adattamento a DreamBank.
"""

import json
import math

from hvdc.config import MAX_INPUT_TOKENS, SEED

#: proporzione di token corrotti nella span corruption, e lunghezza media di una
#: span. Sono i valori di T5 (Raffel et al., 2020), non riaperti qui.
CORRUZIONE = 0.15
LUNGHEZZA_SPAN = 3.0


class Accumulatore:
    """Somma log-verosimiglianze negative e token, e ne fa una perplessita'.

    Tenuto separato dal modello apposta: e' la parte dove un errore non si
    vede, ed e' l'unica testabile senza una GPU.
    """

    def __init__(self):
        self.nll = 0.0
        self.token = 0
        #: {dream_id: [nll, token]}. Serve al bootstrap del delta, che
        #: ricampiona i sogni: dal solo totale non si potrebbe
        self.per_sogno = {}

    def aggiungi(self, nll_somma, n_token, sogno=None):
        """`nll_somma` e' gia' sommata sui token, non mediata."""
        if n_token < 0:
            raise ValueError("numero di token negativo")
        self.nll += float(nll_somma)
        self.token += int(n_token)
        if sogno is not None:
            voce = self.per_sogno.setdefault(sogno, [0.0, 0])
            voce[0] += float(nll_somma)
            voce[1] += int(n_token)
        return self

    def _per_riga(self, perdita, valido, sogni):
        """Una riga del lotto per sogno: somma per riga, poi per sogno."""
        nll = (perdita * valido).sum(dim=1).tolist()
        tok = valido.sum(dim=1).tolist()
        for s, a, b in zip(sogni, nll, tok):
            self.aggiungi(a, b, sogno=s)

    @property
    def perplessita(self):
        if self.token == 0:
            raise ValueError("nessun token accumulato: perplessita' indefinita")
        return math.exp(self.nll / self.token)

    def stato(self):
        return {"nll_totale": self.nll, "token": self.token,
                "perplessita": self.perplessita}


def _lotti(sequenze, dimensione):
    """Batch di lunghezza simile, per pagare meno padding.

    E' il punto 2 della Sessione 12: niente packing, padding dinamico con le
    sequenze raggruppate per lunghezza. Identico per i tre modelli, cosi' il
    confronto fra architetture non eredita anche una differenza di trattamento.
    """
    ordinate = sorted(range(len(sequenze)), key=lambda i: len(sequenze[i]))
    for i in range(0, len(ordinate), dimensione):
        yield ordinate[i:i + dimensione]


def perplessita_causale(model, tokenizer, testi, batch=8,
                        max_length=MAX_INPUT_TOKENS, device=None, ids_sogni=None):
    """Perplessita' di un modello decoder-only sui testi dati.

    Il primo token di ogni sequenza non ha un predecessore, quindi i token
    effettivamente predetti sono `n - 1`: contarli tutti sottostimerebbe la
    perplessita' in modo proporzionale alla brevita' dei sogni.

    Con `ids_sogni` registra anche la perdita sogno per sogno, per il bootstrap.
    """
    import torch

    model.eval()
    acc = Accumulatore()
    ids = [tokenizer(t, truncation=True, max_length=max_length)["input_ids"]
           for t in testi]

    with torch.no_grad():
        for indici in _lotti(ids, batch):
            gruppo = [ids[i] for i in indici]
            larghezza = max(len(g) for g in gruppo)
            pad = tokenizer.pad_token_id or 0
            x = torch.tensor([g + [pad] * (larghezza - len(g)) for g in gruppo])
            att = torch.tensor([[1] * len(g) + [0] * (larghezza - len(g)) for g in gruppo])
            if device is not None:
                x, att = x.to(device), att.to(device)

            logits = model(input_ids=x, attention_mask=att).logits
            # allineamento: il logit in posizione t predice il token t+1
            pred = logits[:, :-1].float()
            vero = x[:, 1:]
            valido = att[:, 1:].bool()

            perdita = torch.nn.functional.cross_entropy(
                pred.reshape(-1, pred.size(-1)), vero.reshape(-1),
                reduction="none").view(vero.shape)
            if ids_sogni is None:
                acc.aggiungi(perdita[valido].sum().item(), int(valido.sum().item()))
            else:
                acc._per_riga(perdita, valido, [ids_sogni[i] for i in indici])
    return acc


def maschera_span(lunghezza, seed, corruzione=CORRUZIONE, lunghezza_span=LUNGHEZZA_SPAN):
    """Quali posizioni corrompere, in modo riproducibile.

    Il seme lo decide chi chiama (`seme_del_sogno`): fisso per sogno nella
    misura, diverso a ogni epoca nell'addestramento.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    da_corrompere = int(round(lunghezza * corruzione))
    if da_corrompere == 0 or lunghezza < 2:
        return []
    n_span = max(1, int(round(da_corrompere / lunghezza_span)))
    inizi = rng.choice(max(1, lunghezza - 1), size=min(n_span, lunghezza - 1),
                       replace=False)
    lung = max(1, da_corrompere // n_span)
    span = [(int(i), min(int(i) + lung, lunghezza)) for i in sorted(inizi)]

    # fonde le span che si sovrappongono: due maschere sullo stesso token
    # produrrebbero un bersaglio ambiguo
    fuse = []
    for a, b in span:
        if fuse and a <= fuse[-1][1]:
            fuse[-1] = (fuse[-1][0], max(fuse[-1][1], b))
        else:
            fuse.append((a, b))
    return fuse


def seme_del_sogno(dream_id, epoca=None):
    """Il seme della maschera di un sogno.

    Senza `epoca` e' il seme della misura sull'hold-out: sempre lo stesso, cosi'
    "prima", "dopo" e ogni epoca intermedia ricostruiscono gli stessi pezzi.
    Con `epoca` e' il seme dell'addestramento, che cambia maschera a ogni
    passata come fanno T5 e RoBERTa. Entrambi riproducibili: un run ripreso
    dopo un'interruzione rivede le stesse maschere che avrebbe visto.
    """
    import hashlib
    chiave = f"{SEED}|span|{dream_id}" if epoca is None else f"{SEED}|span|{dream_id}|{epoca}"
    return int(hashlib.sha256(chiave.encode()).hexdigest()[:8], 16)


def perplessita_span(model, tokenizer, testi, ids_sogni, sentinelle, inizio,
                     batch=8, max_length=MAX_INPUT_TOKENS, device=None):
    """Perplessita' di T5Gemma 2 sul suo obiettivo: ricostruire i pezzi nascosti.

    Le maschere sono quelle fisse della misura, una per sogno, quindi ogni
    epoca e il modello di partenza vengono interrogati sugli stessi pezzi.
    Nella media entrano solo i token del testo nascosto: le sentinelle nel
    bersaglio sono escluse (punto 3 in testa al modulo). Non confrontabile con
    `perplessita_causale`: e' un altro compito.
    """
    import torch

    from hvdc.tapt.data import IGNORA, collaziona_span, corrompi

    model.eval()
    acc = Accumulatore()
    ids = [tokenizer(t, truncation=True, max_length=max_length)["input_ids"]
           for t in testi]
    coppie = []
    for seq, sogno in zip(ids, ids_sogni):
        ingresso, bersaglio = corrompi(seq, sogno, sentinelle)
        if bersaglio:
            coppie.append({"ingresso": ingresso, "bersaglio": bersaglio,
                           "sogno": sogno})
    if not coppie:
        return acc
    da_escludere = torch.tensor(sorted(set(sentinelle)))
    pad = tokenizer.pad_token_id or 0

    with torch.no_grad():
        for indici in _lotti([c["ingresso"] for c in coppie], batch):
            lotto = collaziona_span([coppie[i] for i in indici], pad, inizio)
            if device is not None:
                lotto = {k: v.to(device) for k, v in lotto.items()}
            logits = model(**lotto).logits.float()
            vero = lotto["labels"]
            valido = (vero != IGNORA) & ~torch.isin(vero, da_escludere.to(vero.device))
            perdita = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                vero.clamp(min=0).reshape(-1),
                reduction="none").view(vero.shape)
            acc._per_riga(perdita, valido, [coppie[i]["sogno"] for i in indici])
    return acc


def delta_bootstrap(storia, n_resamples=1000, level=0.95, seed=0):
    """Il delta di perplessita' prima/dopo, con un intervallo che sconta la scelta.

    L'epoca "dopo" e' scelta sullo stesso hold-out su cui poi la si misura, e
    scegliere il migliore fra cinque su un campione finito porta con se' un po'
    di fortuna (Cawley & Talbot, 2010). Invece di dividere l'hold-out -- che al
    T5 lascerebbe la meta' dei suoi 23 mila token -- **ogni ricampionamento
    rifa' la scelta**: l'intervallo contiene cosi' anche l'ottimismo della
    scelta, non solo il rumore della misura.

    Ricampiona i sogni, come `hvdc.eval.metrics.bootstrap_ci` per la Macro F1,
    con le stesse convenzioni: 1000 ricampionamenti, 95 %, seme 0, percentili.
    `storia` e' quella di `addestra`: l'epoca 0 e' il "prima" e non e' mai
    candidata. Per scegliere fra piu' run -- la griglia dei learning rate --
    si passa un "prima" solo e le voci di tutti i run, ciascuna con un campo
    `candidato` che la identifica: la scelta si rifa' allora su learning rate
    ed epoca insieme, e l'intervallo sconta entrambe. Il delta e' relativo, `dopo / prima - 1`: negativo vuol dire che
    la perplessita' e' scesa.
    """
    import numpy as np

    epoche = [v["epoca"] for v in storia]
    if 0 not in epoche or len(epoche) < 2:
        raise ValueError("servono l'epoca 0 e almeno un'epoca addestrata")
    sogni = sorted(storia[0]["holdout"]["per_sogno"])
    for v in storia:
        if sorted(v["holdout"]["per_sogno"]) != sogni:
            raise ValueError(f"l'epoca {v['epoca']} e' misurata su sogni diversi")
    nll = np.array([[v["holdout"]["per_sogno"][s][0] for s in sogni] for v in storia])
    tok = np.array([[v["holdout"]["per_sogno"][s][1] for s in sogni] for v in storia])
    zero = epoche.index(0)
    candidate = [i for i, e in enumerate(epoche) if e != 0]

    def delta(pesi):
        # pesi: (r, sogni) quante volte ogni sogno compare nel ricampionamento
        ppl = np.exp((pesi @ nll.T) / (pesi @ tok.T))        # (r, epoche)
        scelta = np.array(candidate)[ppl[:, candidate].argmin(axis=1)]
        dopo = ppl[np.arange(len(ppl)), scelta]
        return dopo / ppl[:, zero] - 1, scelta

    stima, scelta = delta(np.ones((1, len(sogni))))
    rng = np.random.default_rng(seed)
    pesi = rng.multinomial(len(sogni), np.full(len(sogni), 1 / len(sogni)),
                           size=n_resamples)
    estratti, scelte = delta(pesi)
    ordinati = np.sort(estratti)
    lo = ordinati[int((1 - level) / 2 * n_resamples)]
    hi = ordinati[min(int((1 + level) / 2 * n_resamples), n_resamples - 1)]
    # non int(): i punti dentro la prima epoca (0.25, ...) diventerebbero 0, il
    # "prima", e la scelta riportata sarebbe quella che per definizione non e'
    # mai candidata
    def numero(e):
        return int(e) if float(e).is_integer() else float(e)

    etichette = [v.get("candidato", numero(v["epoca"])) for v in storia]
    frequenze = {etichette[i]: float((scelte == i).mean()) for i in candidate}
    return {"delta_relativo": float(stima[0]), "ic_basso": float(lo),
            "ic_alto": float(hi), "livello": level, "ricampionamenti": n_resamples,
            "epoca_scelta": etichette[scelta[0]],
            "frequenza_scelta": frequenze}


def salva(percorso, misure):
    """Atomico: e' cosi' che si salvano tutte le storie dei run (`hvdc.salvataggi`)."""
    from hvdc.salvataggi import scrivi_json

    scrivi_json(percorso, misure, indent=2, ensure_ascii=False)
