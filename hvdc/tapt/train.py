"""Pre-training adattivo al compito sul silver (Sessione 12 della roadmap).

Adatta i tre modelli al vocabolario e allo stile narrativo di DreamBank prima di
qualunque esposizione a HVdC. Nessuna etichetta e' coinvolta, quindi nessun
errore di annotazione puo' entrare: e' l'unico uso del silver che non porta
rischi.

Un obiettivo per architettura, per necessita' e non per scelta sperimentale:
span corruption per T5Gemma 2, causal LM per i due Gemma. Ognuno con l'obiettivo
per cui la sua architettura e' stata progettata.

Le decisioni della Sessione 12, tutte prese prima di affittare la scheda:

- **Finestra 1024**, identica per i tre modelli e identica al fine-tuning.
- **Niente packing**: padding dinamico con i batch raggruppati per lunghezza. Il
  packing sarebbe piu' efficiente, ma e' naturale per il causal LM e scomodo per
  la span corruption, e introdurrebbe un trattamento diverso per architettura --
  cioe' una seconda variabile dentro il confronto che dovrebbe isolarne una.
- **Cinque epoche, un checkpoint per epoca, si tiene il migliore** sulla
  perplessita' dell'hold-out. Fermarsi alla prima risalita costerebbe meno, ma
  le curve non sono lisce: un'epoca puo' salire e la successiva scendere piu' in
  basso di tutte.
- **NF4 con compute in bfloat16**, mai int8: `LLM.int8` calcola in fp16 e Gemma
  ci va in overflow, emettendo logit NaN senza che nulla si fermi ([F13]).
- **Gli adapter solo sul ramo linguistico** ([F14]). Vale qui quanto alla
  Sessione 13: se il TAPT spendesse un quarto della capacita' di Gemma 3 sulla
  torre visiva e niente di quella di Gemma 4, il pre-training sarebbe diverso
  per modello prima ancora di cominciare.

L'adapter prodotto qui va **fuso nei pesi base** prima che il fine-tuning ne
apra uno nuovo (`fondi`): continuare ad addestrare lo stesso adapter gli fa fare
due lavori con un solo budget di capacita', e confonde cio' che il TAPT ha
contribuito.
"""

import json
import time

from hvdc.config import (
    BASE_PRECISION, COMPUTE_DTYPE, HF_MODELS, HF_REVISIONS, MAX_INPUT_TOKENS, SEED,
)
from hvdc.paths import CHECKPOINTS, TAPT_PERPLEXITY
from hvdc.tapt import holdout as H
from hvdc.tapt.perplexity import perplessita_causale, salva

#: suffissi dei moduli su cui LoRA puo' agganciarsi. Sono nomi, non percorsi:
#: da soli non bastano, perche' gli stessi nomi esistono anche nella torre
#: visiva -- vedi `moduli_lora`.
LORA_SUFFISSI = ("q_proj", "k_proj", "v_proj", "o_proj",
                 "gate_proj", "up_proj", "down_proj")

#: rami da escludere. Il compito e' solo testo: qualunque adapter finisca qui e'
#: capacita' spesa su una modalita' che non useremo mai.
RAMI_ESCLUSI = ("vision", "siglip", "image", "audio", "speech", "multi_modal",
                "mm_projector")

#: iperparametri LoRA, identici per i tre modelli
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

#: tetto sulle epoche. Non e' il numero scelto: e' il limite entro cui si
#: cerca il migliore sulla perplessita' dell'hold-out.
EPOCHE_MAX = 5

#: fin dove si estende un run il cui minimo cade all'ultima epoca (deciso il
#: 2026-10-23). Il tetto di cinque era un limite di ricerca, non una scelta: un
#: run ancora in discesa alla quinta non ha trovato il suo minimo, e la regola,
#: uguale per tutti, e' continuare un'epoca alla volta finche' la curva risale.
#: Il tetto esiste perche' il costo non resti aperto; un run che lo raggiunge
#: ancora in discesa si dichiara irrisolto.
EPOCHE_TETTO = 15

#: punti di misura dentro la prima epoca, oltre alla sua fine. Il primo run di
#: Gemma 3 ha avuto il minimo alla prima misura dopo lo 0 -- la fine
#: dell'epoca 1 -- e da li' in poi e' risalito su 52 collection su 57: il
#: minimo vero poteva stare prima, dove nessuno guardava. La curva e' ripida
#: solo all'inizio, quindi la griglia fine serve li' e non nelle epoche dopo.
FRAZIONI_PRIMA_EPOCA = (0.25, 0.5, 0.75)

#: learning rate del TAPT, costante. 2e-4 e' quello di QLoRA per i modelli
#: fino a 13 B, ed e' il primo run di tutti e tre.
LR = 2e-4

#: la griglia della ricerca, uguale per i tre modelli (decisa il 2026-10-22,
#: prima di vedere un solo numero dei run nuovi). Solo verso il basso, ciascuno
#: la meta' del precedente: col minimo gia' entro la prima epoca per tutti e
#: tre, un passo piu' lungo arriverebbe prima allo stesso punto, non piu' in
#: basso; e la perdita di T5Gemma 2 che sale dopo l'epoca 1 indica un passo
#: troppo lungo, non troppo corto ([F22]).
LR_GRIGLIA = (2e-4, 1e-4, 5e-5, 2.5e-5)
# 2.5e-5 aggiunto il 2026-10-23 per la regola fissata prima dei run: Gemma 4 e
# T5Gemma 2 avevano vinto a 5e-5, il bordo. Se vince anche questo, si dimezza
# ancora, per tutti e tre.


def moduli_lora(modello, suffissi=LORA_SUFFISSI, esclusi=RAMI_ESCLUSI):
    """I percorsi completi dei moduli da adattare, esclusa ogni torre non testuale.

    Perche' i percorsi e non i nomi. `q_proj` esiste identico nel modello di
    linguaggio e nella torre visiva: passando il nome nudo, PEFT aggancia
    entrambi. Misurato alla Sessione 8: il 25,4% degli adapter di Gemma 3 e il
    14,5% di quelli di T5Gemma 2 finivano sulla visione, e nessuno di quelli di
    Gemma 4 ([F14]). Tre proporzioni diverse sono tre capacita' effettive
    diverse, e RQ2 confronterebbe quelle invece delle architetture.

    Il filtro guarda il percorso **intero**. Cercare in una chiave troncata e'
    l'errore che alla Sessione 8 faceva risultare zero le torri di Gemma 4: non
    un risultato, una domanda mal posta.
    """
    trovati = []
    for nome, modulo in modello.named_modules():
        if not nome.endswith(suffissi):
            continue
        if any(r in nome.lower() for r in esclusi):
            continue
        if not hasattr(modulo, "weight"):
            continue
        trovati.append(nome)
    if not trovati:
        raise RuntimeError(
            f"nessun modulo adattabile trovato fra {suffissi}: i nomi sono "
            "cambiati, e addestrare cosi' produrrebbe un adapter vuoto")
    return trovati


def conta_per_ramo(nomi, esclusi=RAMI_ESCLUSI):
    """Quanti moduli per ramo: serve al report, e a poter dire 0 con una misura."""
    conti = {r: sum(1 for n in nomi if r in n.lower()) for r in esclusi}
    conti["linguaggio"] = len(nomi) - sum(conti.values())
    return conti


def e_seq2seq(chiave):
    return chiave == "t5gemma2"


def carica(chiave, device_map="auto", da_tapt=False):
    """Modello quantizzato NF4 con compute bf16, piu' il suo tokenizer.

    Mai int8: `LLM.int8` calcola in fp16 qualunque dtype si chieda, e Gemma ci
    va in overflow producendo logit NaN che il greedy decoding nasconde dietro
    testo fluente ([F13]). NF4 usa anche meno memoria.
    """
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig

    repo, rev = HF_MODELS[chiave], HF_REVISIONS[chiave]
    if da_tapt:
        # i pesi col TAPT gia' fuso dentro. Un percorso locale, quindi niente
        # revisione: la riproducibilita' qui la da' il checkpoint, non l'hub.
        fusi = percorso_fuso(chiave)
        if not fusi.exists():
            raise FileNotFoundError(
                f"{fusi} assente: il TAPT non e' stato fuso. `fondi()` va "
                "eseguito prima che il fine-tuning apra un adapter nuovo, "
                "altrimenti lo stesso adapter farebbe due lavori con un solo "
                "budget di capacita'")
        repo, rev = str(fusi), None
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=getattr(torch, COMPUTE_DTYPE),
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    if e_seq2seq(chiave):
        from transformers import AutoModelForSeq2SeqLM as Auto
    else:
        from transformers import AutoModelForCausalLM as Auto
    modello = Auto.from_pretrained(repo, revision=rev, quantization_config=qcfg,
                                   device_map=device_map)
    return modello, tok


def prepara_peft(chiave, modello, r=LORA_R, alpha=LORA_ALPHA):
    """Aggancia LoRA al solo ramo linguistico e restituisce il modello PEFT."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    # esplicito: senza, torch avverte, e dalla 2.9 solleva
    modello = prepare_model_for_kbit_training(
        modello, gradient_checkpointing_kwargs={"use_reentrant": False})
    bersagli = moduli_lora(modello)
    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=LORA_DROPOUT, bias="none",
        target_modules=bersagli,
        task_type="SEQ_2_SEQ_LM" if e_seq2seq(chiave) else "CAUSAL_LM",
    )
    return get_peft_model(modello, cfg), conta_per_ramo(bersagli)


def scheda():
    """Il nome della GPU. Va registrato per ogni run: `CLAUDE.md` vieta di
    variare hardware fra modelli, e una regola non verificabile non e' una
    regola."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu / sconosciuta"


def nome_lr(lr):
    """`lr2e-04`: un nome di cartella e di file per ogni punto della griglia."""
    # la mantissa senza zeri in coda: `.0e` arrotondava 2.5e-5 a 2e-05, `.1e`
    # arrotonderebbe 1.25e-5 -- il passo dopo il bordo -- a 1.2e-05
    mantissa, esponente = f"{lr:.3e}".split("e")
    return f"lr{mantissa.rstrip('0').rstrip('.')}e{esponente}"


def percorso_checkpoint(chiave, epoca=None, lr=None):
    """`<chiave>_tapt/[lr.../][epocaN]`. Senza `lr` e' la radice comune, dove
    sta anche il modello fuso: uno solo per modello, quello scelto."""
    base = CHECKPOINTS / f"{chiave}_tapt"
    if lr is not None:
        base = base / nome_lr(lr)
    return base if epoca is None else base / nome_epoca(epoca)


def nome_epoca(epoca):
    """`epoca1` per un'epoca intera, `epoca0.25` per un punto dentro la prima.

    Un numero solo per entrambi, perche' scelta, bootstrap e fusione li trattano
    allo stesso modo: sono tutti candidati sulla stessa curva.
    """
    if float(epoca).is_integer():
        return f"epoca{int(epoca)}"
    return f"epoca{epoca:g}"


def punti_intermedi(n_lotti, accumulo, frazioni=FRAZIONI_PRIMA_EPOCA):
    """Dopo quale lotto misurare, per ogni frazione: {lotto: posizione reale}.

    Solo a fine passo dell'ottimizzatore, dove i pesi sono quelli di un modello
    che si potrebbe davvero tenere. La posizione riportata e' quella raggiunta,
    non quella chiesta: su pochi lotti le due differiscono, e un'etichetta
    "0.25" su un punto a 0.5 sarebbe falsa. La fine dell'epoca e' esclusa: la
    misura gia' il ciclo.
    """
    import math

    punti = {}
    for f in frazioni:
        lotto = math.ceil(f * n_lotti / accumulo) * accumulo
        if 0 < lotto < n_lotti:
            punti[lotto] = round(lotto / n_lotti, 2)
    return punti


def percorso_fuso(chiave):
    """Dove `fondi` scrive e `carica(da_tapt=True)` legge: un solo posto.

    Erano due percorsi diversi -- `epocaN_merged` in scrittura, `merged` in
    lettura -- e il fine-tuning dopo il TAPT non avrebbe trovato i pesi.
    """
    return percorso_checkpoint(chiave) / "merged"


def fondi(chiave, epoca, percorso=None, lr=None):
    """Fonde l'adapter del TAPT nei pesi base e salva il risultato.

    Da fare prima che il fine-tuning apra un adapter nuovo. Continuare ad
    addestrare lo stesso gli farebbe fare due lavori con un budget solo di
    capacita', e renderebbe impossibile dire quanto ha contribuito il TAPT --
    che e' proprio cio' che l'ablazione della Sessione 14 deve misurare.

    Nota: la fusione richiede i pesi base in piena precisione, non quantizzati.
    Un adapter addestrato su pesi NF4 e fuso su pesi bf16 non e' esattamente lo
    stesso modello; e' la pratica corrente di QLoRA e va dichiarata, non
    nascosta.
    """
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer,
    )

    repo, rev = HF_MODELS[chiave], HF_REVISIONS[chiave]
    Auto = AutoModelForSeq2SeqLM if e_seq2seq(chiave) else AutoModelForCausalLM
    try:
        base = Auto.from_pretrained(repo, revision=rev,
                                    dtype=getattr(torch, COMPUTE_DTYPE),
                                    device_map="cpu")
    except ImportError as e:
        if "torchao" in str(e):
            # Non lo usiamo: e' l'immagine Kaggle che ne monta una versione
            # vecchia, e transformers la rifiuta caricando pesi NON quantizzati
            # -- cioe' solo qui, dopo che tutto il resto del ciclo e' passato.
            raise ImportError(
                "torchao troppo vecchio per transformers, e questo progetto non "
                "lo usa: `pip uninstall -y torchao` (assente, il controllo non "
                "scatta) oppure `pip install -U 'torchao>=0.16'`"
            ) from e
        raise
    sorgente = percorso or percorso_checkpoint(chiave, epoca, lr)
    unito = PeftModel.from_pretrained(base, sorgente)
    unito = unito.merge_and_unload()
    # un `percorso` esplicito e' lo smoke, che non deve toccare il posto vero
    destinazione = (percorso_fuso(chiave) if percorso is None
                    else sorgente.parent / f"{sorgente.name}_merged")
    unito.save_pretrained(destinazione)
    # anche il tokenizer: `carica(da_tapt=True)` lo legge da qui, e senza
    # fallirebbe prima ancora di caricare i pesi
    AutoTokenizer.from_pretrained(repo, revision=rev).save_pretrained(destinazione)
    # quale epoca e' stata fusa va scritto accanto ai pesi, non ricordato
    (destinazione / "origine.json").write_text(
        json.dumps({"modello": chiave, "epoca": epoca, "lr": lr,
                    "revisione_base": rev},
                   indent=2), encoding="utf-8")
    print(f"adapter {sorgente.name} fuso in {destinazione}")
    return destinazione


def misura_holdout(chiave, modello, tok, batch=4, limite=None, device=None):
    """La misura sull'hold-out, ognuno sul proprio obiettivo.

    Per i due Gemma la perplessita' causale; per T5Gemma 2 quella della span
    corruption sui pezzi nascosti, con le maschere fisse della misura. Le due
    non sono confrontabili fra loro, e il risultato porta scritto quale delle
    due e': si confrontano solo epoche dello stesso modello.

    `limite` tronca l'hold-out e serve solo alla prova in piccolo.
    """
    from hvdc.tapt import data as D
    from hvdc.tapt.perplexity import perplessita_span

    testi, ids_sogni = H.carica_testi("holdout"), H.carica("holdout")
    if limite:
        testi, ids_sogni = testi[:limite], ids_sogni[:limite]
    if e_seq2seq(chiave):
        acc = perplessita_span(
            modello, tok, testi, ids_sogni, D.sentinelle_di(tok),
            D.inizio_decoder(tok, getattr(modello, "config", None)),
            batch=batch, max_length=MAX_INPUT_TOKENS, device=device)
        obiettivo = "span corruption, solo testo nascosto"
    else:
        acc = perplessita_causale(modello, tok, testi, batch=batch,
                                  max_length=MAX_INPUT_TOKENS, device=device,
                                  ids_sogni=ids_sogni)
        obiettivo = "causale"
    # per_sogno serve al bootstrap del delta (`perplexity.delta_bootstrap`)
    return {"obiettivo": obiettivo, "perplessita": acc.perplessita,
            "token": acc.token, "sogni": len(testi), "per_sogno": acc.per_sogno}


def registra(chiave, misure, scheda_run=None):
    """Accumula le misure per modello in un solo file, senza perdere le altre.

    `scheda_run` e' la scheda su cui il modello e' stato addestrato, quando la
    registrazione avviene altrove (la scelta fra learning rate gira dopo i run);
    senza, e' quella di questa macchina.
    """
    if misure.get("limite"):
        raise ValueError("una prova con `limite` non va in perplexity.json: "
                         "i suoi numeri sembrerebbero confrontabili e non lo sono")
    TAPT_PERPLEXITY.parent.mkdir(parents=True, exist_ok=True)
    tutto = {}
    if TAPT_PERPLEXITY.exists():
        tutto = json.loads(TAPT_PERPLEXITY.read_text(encoding="utf-8"))
    tutto[chiave] = {**misure, "scheda": scheda_run or scheda(), "seed": SEED,
                     "precisione": BASE_PRECISION, "compute_dtype": COMPUTE_DTYPE,
                     "finestra": MAX_INPUT_TOKENS,
                     "quando": time.strftime("%Y-%m-%d %H:%M")}
    salva(TAPT_PERPLEXITY, tutto)
    return tutto


def _completa(cartella):
    """Un'epoca conta come fatta solo se tutto cio' che serve a riprenderla c'e'."""
    return all((cartella / f).exists() for f in
               ("adapter_model.safetensors", "ottimizzatore.pt", "storia.json"))


def ultima_epoca_completa(radice, epoche):
    # fino al tetto: un run esteso ha epoche oltre quelle chieste
    for epoca in range(max(epoche, EPOCHE_TETTO), 0, -1):
        if _completa(radice / f"epoca{epoca}"):
            return epoca
    return 0


def migliore(storia):
    """L'epoca con la perplessita' piu' bassa sull'hold-out, esclusa la 0.

    La 0 e' il modello prima del TAPT: e' il termine di paragone, non un
    candidato. Le curve non sono lisce, quindi si guardano tutte le epoche
    invece di fermarsi alla prima risalita. I punti dentro la prima epoca
    (`FRAZIONI_PRIMA_EPOCA`) sono candidati come le epoche intere.
    """
    candidate = [v for v in storia if v["epoca"] > 0]
    if not candidate:
        return None
    return min(candidate, key=lambda v: v["holdout"]["perplessita"])["epoca"]


def addestra(chiave, epoche=EPOCHE_MAX, batch=4, lr=LR, accumulo=4,
             device="cuda", limite=None, radice=None, riprendi=False,
             frazioni=FRAZIONI_PRIMA_EPOCA, estendi=False):
    """Il ciclo: un checkpoint per epoca, e si tiene il migliore sull'hold-out.

    Con `estendi`, finite le `epoche`, si continua un'epoca alla volta finche'
    il minimo cade sull'ultima, fino a `EPOCHE_TETTO`. Col learning rate
    costante, continuare da un checkpoint e' identico ad aver chiesto piu'
    epoche dall'inizio.

    Dentro la **prima epoca** si misura anche alle `frazioni`, con un
    checkpoint ciascuna (`epoca0.25`, ...): e' li' che la curva scende di piu',
    e misurare solo a fine epoca puo' scavalcare il minimo. Quei checkpoint
    hanno solo l'adapter, non l'ottimizzatore: servono a scegliere e a fondere,
    non a riprendere. Un job fermato a meta' dell'epoca 1 la rifa' da capo.

    Misurare non cambia l'addestramento: lo stato del generatore casuale viene
    ripristinato dopo la misura, e il modello torna in modalita' train. Un run
    con le misure intermedie ripercorre quindi la traiettoria di uno senza, e
    la fine dell'epoca 1 deve dare lo stesso numero.

    Non ci si ferma alla prima risalita (l'alternativa considerata alla
    Sessione 12): le curve non sono lisce, e un'epoca puo' salire mentre la
    successiva scende piu' in basso di tutte. Le epoche inutili costano poco;
    un modello peggiore scelto per un rimbalzo costa per tutto il resto.

    L'**epoca 0** e' la misura "prima": il modello con l'adapter appena
    agganciato, che parte da zero e quindi non cambia nulla. Misurarla qui e
    non sul modello nudo fa si' che fra "prima" e "dopo" l'unica differenza sia
    l'addestramento, non anche il modo in cui il modello e' stato preparato.

    Tutti e tre scelgono l'epoca con la stessa regola, ciascuno sul proprio
    obiettivo (`misura_holdout`).

    `riprendi` riparte dall'ultima epoca completa sotto `radice`: un job fermato
    dal limite delle 24 ore perde al piu' l'epoca in corso. La ripresa e'
    esatta, perche' ordine dei lotti, maschere e dropout hanno un seme per
    epoca, e lo stato dell'ottimizzatore viene salvato con l'adapter.

    `limite` tronca train e hold-out: serve alle prove, non a un run vero, e
    `registra` rifiuta un esito che lo porti.
    """
    import torch

    from hvdc.tapt import data as D

    radice = radice or percorso_checkpoint(chiave, lr=lr)
    modello, tok = carica(chiave)
    modello, rami = prepara_peft(chiave, modello)
    print(f"{chiave}: adapter su {rami['linguaggio']} moduli del ramo "
          f"linguistico, {sum(v for k, v in rami.items() if k != 'linguaggio')} "
          f"sulle altre torri")

    testi = H.carica_testi("train")
    ids_sogni = H.carica("train")
    if limite:
        testi, ids_sogni = testi[:limite], ids_sogni[:limite]
    sequenze = D.tokenizza(tok, testi, max_length=MAX_INPUT_TOKENS)
    pad = tok.pad_token_id or 0
    sentinelle = D.sentinelle_di(tok) if e_seq2seq(chiave) else None
    inizio = (D.inizio_decoder(tok, getattr(modello, 'config', None))
              if e_seq2seq(chiave) else None)

    ottimizzatore = torch.optim.AdamW(
        [p for p in modello.parameters() if p.requires_grad], lr=lr)

    storia, prima = [], 0
    if riprendi:
        prima = ultima_epoca_completa(radice, epoche)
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

    def misura():
        return misura_holdout(chiave, modello, tok, batch=batch,
                              limite=limite, device=device)

    if prima == 0:
        voce = {"epoca": 0, "perdita": None, "secondi": 0, "scheda": scheda(),
                "holdout": misura()}
        storia.append(voce)
        print(f"  epoca 0 (prima del TAPT): ppl hold-out "
              f"{voce['holdout']['perplessita']:.3f}")

    epoca = prima
    while True:
        epoca += 1
        if epoca > epoche:
            if not (estendi and epoca <= EPOCHE_TETTO
                    and migliore(storia) == epoca - 1):
                break
            print(f"  il minimo e' all'ultima epoca ({epoca - 1}): si continua")
        modello.train()
        # il dropout di LoRA e' casuale: con un seme per epoca, un run ripreso
        # rifa' esattamente cio' che avrebbe fatto senza interruzione
        torch.manual_seed(SEED + epoca)
        # inizio_t, non inizio: quel nome e' il token di partenza del decoder, e
        # sovrascriverlo col cronometro mandava a T5Gemma 2 un timestamp come
        # primo token di ogni bersaglio
        inizio_t = time.time()
        perdita_totale, passi = 0.0, 0
        lotti = list(D.lotti_per_lunghezza(sequenze, batch,
                                           mescola_seed=SEED + epoca))
        intermedi = punti_intermedi(len(lotti), accumulo, frazioni) if epoca == 1 else {}
        for n, indici in enumerate(lotti):
            if e_seq2seq(chiave):
                gruppo = []
                for i in indici:
                    # maschera nuova a ogni epoca: fissa, il T5 ricostruirebbe
                    # sempre lo stesso 15 % di ogni sogno
                    ing, ber = D.corrompi(sequenze[i], ids_sogni[i], sentinelle,
                                          epoca=epoca)
                    # un sogno di tre token non ha niente da nascondere: come
                    # nella misura, resta fuori. Un lotto di soli sogni cosi'
                    # -- i lotti sono per lunghezza, quindi capita -- dava
                    # etichette larghe zero e fermava il run a meta' epoca
                    if ber:
                        gruppo.append({"ingresso": ing, "bersaglio": ber})
                lotto = D.collaziona_span(gruppo, pad, inizio) if gruppo else None
            else:
                lotto = D.collaziona_causale([sequenze[i] for i in indici], pad)
            if lotto is not None:
                lotto = {k: v.to(device) for k, v in lotto.items()}
                perdita = modello(**lotto).loss / accumulo
                perdita.backward()
                perdita_totale += perdita.item() * accumulo
                passi += 1
            if (n + 1) % accumulo == 0:
                ottimizzatore.step()
                ottimizzatore.zero_grad()
            if n + 1 in intermedi:
                punto = epoca - 1 + intermedi[n + 1]
                # la misura non deve spostare il generatore, o dropout e ordine
                # del resto dell'epoca divergerebbero da un run senza misure
                stato_cpu = torch.random.get_rng_state()
                stato_cuda = (torch.cuda.get_rng_state_all()
                              if torch.cuda.is_available() else None)
                voce = {"epoca": punto, "perdita": perdita_totale / max(passi, 1),
                        "secondi": round(time.time() - inizio_t), "scheda": scheda(),
                        "holdout": misura()}
                torch.random.set_rng_state(stato_cpu)
                if stato_cuda is not None:
                    torch.cuda.set_rng_state_all(stato_cuda)
                # la misura mette il modello in eval: senza, il resto
                # dell'epoca girerebbe senza dropout
                modello.train()
                storia.append(voce)
                modello.save_pretrained(radice / nome_epoca(punto))
                print(f"  epoca {punto:g}: perdita {voce['perdita']:.4f}, ppl "
                      f"hold-out {voce['holdout']['perplessita']:.3f}")
        ottimizzatore.step()
        ottimizzatore.zero_grad()

        durata = time.time() - inizio_t
        voce = {"epoca": epoca, "perdita": perdita_totale / max(passi, 1),
                "secondi": round(durata), "scheda": scheda(), "holdout": misura()}
        storia.append(voce)

        # storia e ottimizzatore per ultimi: la loro presenza e' cio' che fa
        # contare l'epoca come completa alla ripresa
        cartella = radice / f"epoca{epoca}"
        modello.save_pretrained(cartella)
        torch.save(ottimizzatore.state_dict(), cartella / "ottimizzatore.pt")
        (cartella / "storia.json").write_text(
            json.dumps(storia, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  epoca {epoca}: perdita {voce['perdita']:.4f}, ppl hold-out "
              f"{voce['holdout']['perplessita']:.3f}, {durata / 60:.1f} min")

    return {"storia": storia, "epoca_migliore": migliore(storia),
            "limite": limite, "obiettivo": storia[0]["holdout"]["obiettivo"]}


def smoke(chiave, sogni=24, batch=2, device="cuda"):
    """Prova meccanica su pochi sogni: il codice gira, non quanto e' buono.

    Pensata per il T4 gratuito di Kaggle, non per la scheda affittata: le ore
    pagate servono al calcolo, non a scoprire che manca un argomento. La
    Sessione 8 ha gia' fatto girare li' tutti e tre i modelli, Gemma 4 compreso
    -- 10,92 GiB di picco contro i 14,6 disponibili.

    Cosa questa prova NON stabilisce, e va detto perche' la tentazione di
    leggerne i numeri e' forte:

    - **i tempi**, che su T4 non sono trasferibili all'Ada. La Sessione 8 aveva
      gia' dichiarato inaffidabili le proprie misure di throughput per questo;
    - **la perplessita'**, perche' il T4 emula il bf16, e la precisione e'
      esattamente cio' che `CLAUDE.md` vieta di variare fra modelli.

    Per questo non scrive nulla in `perplexity.json`: un numero prodotto qui
    sembrerebbe confrontabile con quelli veri e non lo e'.
    """
    esito = addestra(chiave, epoche=1, batch=batch, device=device, limite=sogni,
                     radice=CHECKPOINTS / f"{chiave}_tapt_smoke")
    assert esito["limite"], "uno smoke run senza limite non e' uno smoke run"
    print(f"\nsmoke {chiave}: il ciclo gira. "
          f"Perdita sull'epoca {esito['storia'][-1]['perdita']:.4f}, "
          f"{esito['storia'][-1]['secondi']}s su {sogni} sogni.")
    print("NON usare questi numeri: T4 con bf16 emulato, e un sottoinsieme.")
    return esito
