"""Spike di fattibilita': i tre modelli si caricano, si addestrano e si vincolano?

Sessione 8 della roadmap. Esiste per fallire adesso invece che dopo sei
addestramenti. Le domande, in ordine di rischio:

1. i repo sono raggiungibili alla revisione fissata in config.py;
2. il modello si carica a 8 bit, e quanta VRAM occupa davvero;
3. PEFT ci attacca un LoRA e qualche passo di training gira -- il caso critico
   e' T5Gemma 2, encoder-decoder, per cui non esiste il ripiego Unsloth;
4. il decoding vincolato produce JSON valido sullo schema HVdC, senza alcun
   addestramento: qui interessa solo che esca JSON, non che sia sensato;
5. quanto costa in latenza il vincolo rispetto alla generazione libera.

Ogni controllo e' isolato: se uno fallisce, gli altri proseguono e il rosso
finisce nel report. Un controllo fallito e' un risultato dello spike, non un
errore dello script -- serve a scegliere il ripiego prima di impegnare la GPU.

Uso:

    python -m hvdc.spike.feasibility --models gemma3            # uno
    python -m hvdc.spike.feasibility --models t5gemma2 gemma4   # piu' d'uno
    python -m hvdc.spike.feasibility --models t5gemma2 --proxy  # taglia piccola

`--proxy` sostituisce il checkpoint con la variante minima della STESSA classe
di architettura, per far girare il codice senza scaricare gigabyte. Vale solo
per t5gemma2: in Gemma 3 e Gemma 4 le taglie piccole sono classi diverse
(Gemma3ForCausalLM contro Gemma3ForConditionalGeneration), quindi un verde sul
proxy non direbbe nulla del modello vero. Lo script si rifiuta di usarlo li'.
"""

import argparse
import json
import platform
import time
import traceback
from datetime import datetime, timezone

from hvdc.config import HF_MODELS, HF_REVISIONS, HF_PARAMS, HF_GATED, SEED
from hvdc.paths import REPORTS, GOLD_CSV

#: proxy piccolo, ammesso solo dove la classe di architettura coincide.
#: Verificato sull'API il 2026-09-07: t5gemma-2 e' T5Gemma2ForConditionalGeneration
#: a tutte e tre le taglie.
PROXY = {
    "t5gemma2": ("google/t5gemma-2-270m-270m", None),
}

#: moduli su cui LoRA va applicato. Nomi comuni alla famiglia Gemma; PEFT li
#: cerca per suffisso, quindi la stessa lista copre encoder, decoder e
#: cross-attention senza elencarli.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]

#: come distribuire i pesi. "auto" lascia decidere accelerate, che con piu'
#: schede spezza il modello; {"": 0} lo tiene tutto sulla prima. Modificato da
#: --single-gpu, perche' l'int8 con i layer distribuiti su schede diverse e'
#: una fonte nota di problemi e va potuto escludere.
DEVICE_MAP = "auto"

#: dtype delle attivazioni. I Gemma sono addestrati in bfloat16 e hanno
#: attivazioni abbastanza ampie da mandare l'fp16 in overflow: il risultato
#: sono logit NaN, che il greedy nasconde invece di segnalare. Modificato da
#: --dtype. Su T4 il bf16 e' emulato, quindi corretto ma lento.
DTYPE = "bfloat16"

#: schema di quantizzazione. Non e' un dettaglio implementativo ma una scelta
#: metodologica, perche' e' identica per i tre modelli e va dichiarata:
#:
#:   int8  LLM.int8 di bitsandbytes. CALCOLA IN FP16 PER COSTRUZIONE, castando
#:         gli input a prescindere dal dtype richiesto. Non espone un compute
#:         dtype, quindi su una famiglia addestrata in bf16 non c'e' rimedio.
#:   nf4   4 bit, con bnb_4bit_compute_dtype impostabile: pesi a 4 bit e
#:         calcolo in bf16. Meno memoria dell'int8, e senza il vincolo sul
#:         dtype di calcolo.
#:   none  nessuna quantizzazione. Serve a stabilire il riferimento: se i logit
#:         sono NaN anche qui, la causa non e' la quantizzazione.
QUANT = "int8"

N_TRAIN_STEPS = 8
N_GEN_DREAMS = 5
MAX_NEW_TOKENS = 256


# --- utilita' ---------------------------------------------------------------

class Check:
    """Un controllo dello spike: esito, durata, dettagli, eventuale traccia."""

    def __init__(self, nome):
        self.nome, self.ok, self.info, self.errore, self.secondi = nome, None, {}, None, 0.0
        self.saltato = False   # non eseguito: diverso da eseguito e fallito

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.secondi = time.time() - self._t0
        if exc is None:
            if self.ok is None:
                self.ok = True
        else:
            self.ok = False
            self.errore = f"{exc_type.__name__}: {exc}"
            self.info["traceback"] = traceback.format_exc()[-1500:]
        return True   # l'eccezione non si propaga: il prossimo controllo parte


def contesto_cuda_morto(errore):
    """Un assert lato device corrompe il contesto CUDA per tutto il processo.

    Da quel momento ogni operazione fallisce con lo stesso messaggio, anche
    quelle che funzionavano un istante prima. Proseguire produrrebbe una
    sfilza di KO che sembrano indipendenti e non lo sono: un report che
    presenta un errore come cinque e' peggio che inutile.
    """
    return errore is not None and (
        "device-side assert" in errore or "CUDA error" in errore
        or "AcceleratorError" in errore)


def controlla_id_token(modello, tok):
    """Gli id del tokenizer stanno dentro la matrice di embedding?

    E' la causa classica di un assert lato device: un id fuori range manda in
    assert il kernel di lookup, e il traceback finisce su una riga innocente
    perche' l'errore e' riportato in modo asincrono. Qui si verifica sulla CPU,
    dove il confronto e' esplicito e l'errore comprensibile.
    """
    emb = modello.get_input_embeddings()
    n_emb = emb.num_embeddings if hasattr(emb, "num_embeddings") else emb.weight.shape[0]
    d = dreams(1)[0]
    ids = tok(prompt_for(d["text"]))["input_ids"]
    return {
        "righe della matrice di embedding": n_emb,
        "vocab del tokenizer": len(tok),
        "id massimo nel prompt": max(ids),
        "id fuori range": max(ids) >= n_emb,
    }


def vram():
    """(allocata, riservata, picco) in GiB, sommate su TUTTE le GPU.

    Sommare non e' un dettaglio: device_map="auto" spalma il modello su piu'
    schede, e le funzioni di torch senza argomento riportano la sola device 0.
    Misurando quella si sottostima l'occupazione di un fattore pari al numero
    di schede -- ed e' esattamente cio' che serve dimensionare.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        g = 2 ** 30
        n = torch.cuda.device_count()
        return (sum(torch.cuda.memory_allocated(i) for i in range(n)) / g,
                sum(torch.cuda.memory_reserved(i) for i in range(n)) / g,
                sum(torch.cuda.max_memory_allocated(i) for i in range(n)) / g)
    except Exception:
        return None


def reset_vram():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
    except Exception:
        pass


def dreams(n):
    """n sogni dal gold, i piu' corti, per non far dipendere lo spike dalla lunghezza."""
    import pandas as pd
    df = pd.read_csv(GOLD_CSV)
    df = df[df["word_count"].between(40, 150)].sort_values("word_count")
    return df.head(n)[["dream_id", "text", "is_9_category_only"]].to_dict("records")


def prompt_for(testo):
    """Formato fisso, identico per tutte le architetture.

    Non si usa il chat template nativo: i checkpoint base non ne hanno uno
    (verificato su gemma-4-12B), e per il confronto e' preferibile un formato
    unico piuttosto che uno diverso per famiglia.
    """
    return ("Code the following dream report using the Hall/Van de Castle system.\n"
            "Answer with JSON only.\n\n"
            f"Dream: {testo}\n\nJSON:")


# --- i controlli ------------------------------------------------------------

def check_repo(chiave, repo, revisione):
    """Il repo esiste, e' accessibile con il token in ambiente, revisione inclusa."""
    c = Check("accesso al repo")
    with c:
        from huggingface_hub import model_info
        d = model_info(repo, revision=revisione, files_metadata=False)
        c.info = {
            "repo": repo,
            "revisione": (revisione or "main")[:12],
            "sha risolto": (d.sha or "")[:12],
            "architettura": (getattr(d, "config", {}) or {}).get("architectures"),
            "gated": getattr(d, "gated", None),
        }
        if revisione and d.sha != revisione:
            c.ok = False
            c.errore = f"sha risolto {d.sha} != revisione fissata {revisione}"
    return c


def check_load(chiave, repo, revisione):
    """Caricamento a 8 bit. Restituisce (check, modello, tokenizer)."""
    c = Check("caricamento a 8 bit")
    modello = tok = None
    with c:
        import torch
        from transformers import AutoTokenizer, AutoConfig, BitsAndBytesConfig

        reset_vram()
        prima = vram()

        cfg = AutoConfig.from_pretrained(repo, revision=revisione)
        arch = (getattr(cfg, "architectures", None) or [None])[0] or ""
        seq2seq = "T5Gemma" in arch or getattr(cfg, "is_encoder_decoder", False)

        tok = AutoTokenizer.from_pretrained(repo, revision=revisione)
        if QUANT == "int8":
            qcfg = BitsAndBytesConfig(load_in_8bit=True)
        elif QUANT == "nf4":
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=getattr(torch, DTYPE),
                bnb_4bit_use_double_quant=True,
            )
        else:
            qcfg = None

        # La classe Auto giusta varia per famiglia: i modelli multimodali non
        # rispondono ad AutoModelForCausalLM. Si prova in ordine e si registra
        # quale ha funzionato -- e' un esito dello spike, serve alla Sessione 13.
        from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM
        candidati = [("AutoModelForSeq2SeqLM", AutoModelForSeq2SeqLM)] if seq2seq else []
        candidati.append(("AutoModelForCausalLM", AutoModelForCausalLM))
        try:
            from transformers import AutoModelForImageTextToText
            candidati.append(("AutoModelForImageTextToText", AutoModelForImageTextToText))
        except ImportError:
            pass

        errori = {}
        for nome, klass in candidati:
            try:
                modello = klass.from_pretrained(
                    repo, revision=revisione, quantization_config=qcfg,
                    device_map=DEVICE_MAP, dtype=getattr(torch, DTYPE),
                )
                c.info["classe Auto"] = nome
                break
            except Exception as e:
                errori[nome] = f"{type(e).__name__}: {e}"[:200]
        if modello is None:
            raise RuntimeError(f"nessuna classe Auto ha caricato il modello: {errori}")

        dopo = vram()
        c.info.update({
            "architettura": arch,
            "encoder-decoder": seq2seq,
            "device_map": DEVICE_MAP,
            "dtype": DTYPE,
            "quantizzazione": QUANT,
            "dtype di calcolo effettivo": (
                "float16 (imposto da LLM.int8, il dtype richiesto non conta)"
                if QUANT == "int8" else DTYPE),
            "schede occupate": len({str(p.device) for p in modello.parameters()}),
            "classi fallite": errori or "nessuna",
            "VRAM dopo il caricamento (GiB)": round(dopo[0], 2) if dopo else "n/d (CPU)",
            "VRAM riservata (GiB)": round(dopo[1], 2) if dopo else "n/d",
            # contati sul modello caricato: con --proxy il valore di config.py
            # e' quello del checkpoint reale e non di quello in memoria
            # sotto nf4 questo conteggio e' inferiore al vero: bitsandbytes
            # impacchetta due pesi a 4 bit in un uint8, e numel() conta i
            # contenitori. Non e' una differenza reale nel modello.
            "parametri caricati (G)": round(
                sum(p.numel() for p in modello.parameters()) / 1e9, 3),
            "parametri attesi da config (G)": round(HF_PARAMS.get(chiave, 0) / 1e9, 2),
        })
        if prima and dopo:
            c.info["delta VRAM (GiB)"] = round(dopo[0] - prima[0], 2)
    return c, modello, tok


def check_coerenza_tokenizer(modello, tok, seq2seq):
    """Tokenizer e modello concordano sul vocabolario?

    Eseguito PRIMA di qualunque generazione, e sulla CPU: se non concordano,
    la prima generazione manda in assert il kernel di embedding e da li' in
    poi il contesto CUDA e' inservibile. Meglio saperlo con un confronto fra
    due numeri che con un traceback asincrono su una riga irrilevante.
    """
    c = Check("coerenza tokenizer/modello")
    with c:
        c.info = controlla_id_token(modello, tok)
        if c.info["id fuori range"]:
            c.ok = False
            c.errore = (f"il tokenizer produce id fino a {c.info['id massimo nel prompt']} "
                        f"ma la matrice di embedding ha "
                        f"{c.info['righe della matrice di embedding']} righe: "
                        f"la generazione andra' in assert lato device")
    return c


def aggiungi_token_type_ids(modello, x):
    """Gemma 3 e 4 pretendono token_type_ids in addestramento.

    Servono a distinguere i token di testo da quelli di immagine. Noi facciamo
    solo testo, quindi sono tutti zeri -- ma il forward li richiede comunque, e
    senza si ferma con "`token_type_ids` is required as a model input when
    training". Aggiunti solo se il modello li accetta davvero, cosi' la stessa
    funzione vale anche per T5Gemma, che non li vuole.
    """
    import inspect
    import torch

    # Dopo get_peft_model il modello e' un involucro con firma generica
    # (*args, **kwargs): ispezionarlo direttamente non trova token_type_ids e
    # il controllo li salta in silenzio. Va scartato l'involucro.
    base = modello
    for _ in range(4):
        if hasattr(base, "get_base_model"):
            base = base.get_base_model()
        elif hasattr(base, "base_model"):
            base = base.base_model
        else:
            break

    try:
        firma = inspect.signature(type(base).forward).parameters
    except (TypeError, ValueError):
        firma = {}
    if "token_type_ids" in firma and "token_type_ids" not in x:
        x = dict(x)
        x["token_type_ids"] = torch.zeros_like(x["input_ids"])
    return x


def check_lora_training(modello, tok, seq2seq):
    """LoRA via PEFT piu' qualche passo reale di training. Il punto critico."""
    c = Check("LoRA + passi di training")
    with c:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        reset_vram()
        # use_reentrant esplicito: senza, torch avverte e dalla 2.9 solleva.
        # Qui la torch e' 2.10, quindi non e' un avviso da rimandare. La
        # variante non reentrant e' anche quella raccomandata.
        modello = prepare_model_for_kbit_training(
            modello, gradient_checkpointing_kwargs={"use_reentrant": False})
        # la cache delle chiavi/valori e' incompatibile con il checkpointing:
        # transformers lo disattiva da se' avvisando, tanto vale dirlo noi
        if hasattr(modello, "config"):
            modello.config.use_cache = False
        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=LORA_TARGETS,
            task_type="SEQ_2_SEQ_LM" if seq2seq else "CAUSAL_LM",
        )
        modello = get_peft_model(modello, lcfg)

        addestrabili = sum(p.numel() for p in modello.parameters() if p.requires_grad)
        totali = sum(p.numel() for p in modello.parameters())
        adattati = sorted({n.split(".lora_A")[0].split(".")[-1]
                           for n, _ in modello.named_parameters() if "lora_A" in n})
        # Questi modelli hanno una torre visiva, e Gemma 4 anche una audio.
        # I nomi dei moduli (q_proj, up_proj...) sono gli stessi ovunque, quindi
        # PEFT ci attacca adattatori anche li': capacita' spesa su modalita' che
        # non usiamo. Va contato, non supposto.
        percorsi = [n for n, _ in modello.named_parameters() if "lora_" in n]

        # Non si indovinano i nomi: si raggruppano gli adattatori per il ramo
        # in cui stanno davvero. T5Gemma chiama encoder/decoder cio' che Gemma
        # chiama language_model, e cercare una chiave sbagliata restituisce
        # zero facendo credere che non ce ne siano.
        # La ricerca va fatta sul percorso INTERO. Raggruppando prima e
        # cercando nella chiave troncata, in Gemma 4 finiva tutto in
        # "base_model.model.model" e il conteggio dava zero: non un risultato
        # ma una domanda mal posta.
        def _contiene(n, *chiavi):
            return any(k in n.lower() for k in chiavi)

        visivi = sum(1 for n in percorsi if _contiene(n, "vision", "siglip", "image"))
        audio = sum(1 for n in percorsi if _contiene(n, "audio", "speech"))

        # il raggruppamento resta, ma solo per mostrare dove stanno: si taglia
        # abbastanza in profondita' da distinguere i rami
        rami = {}
        for n in percorsi:
            pezzi = [x for x in n.split(".") if not x.isdigit()]
            ramo = ".".join(pezzi[:5])
            rami[ramo] = rami.get(ramo, 0) + 1

        c.info.update({
            "parametri addestrabili": f"{addestrabili:,} ({addestrabili/totali:.3%})",
            "moduli adattati": adattati or "NESSUNO",
            "adattatori totali": len(percorsi),
            "adattatori sulla torre visiva": f"{visivi} ({visivi/len(percorsi):.1%})",
            "adattatori sulla torre audio": f"{audio} ({audio/len(percorsi):.1%})",
            "distribuzione per ramo": dict(sorted(rami.items(),
                                                  key=lambda kv: -kv[1])[:8]),
        })
        if not adattati:
            raise RuntimeError(f"LoRA non ha agganciato nulla; target attesi {LORA_TARGETS}")

        esempi = dreams(N_TRAIN_STEPS)
        ott = torch.optim.AdamW([p for p in modello.parameters() if p.requires_grad], lr=1e-4)
        modello.train()
        dev = next(modello.parameters()).device

        t0 = time.time()
        perdite = []
        for d in esempi:
            testo = prompt_for(d["text"])
            if seq2seq:
                x = tok(testo, return_tensors="pt", truncation=True, max_length=512).to(dev)
                y = tok('{"char": ["1MKA"]}', return_tensors="pt").to(dev)
                etichette = y["input_ids"]
            else:
                pieno = testo + ' {"char": ["1MKA"]}'
                x = tok(pieno, return_tensors="pt", truncation=True, max_length=768).to(dev)
                etichette = x["input_ids"]
            x = aggiungi_token_type_ids(modello, x)

            try:
                out = modello(**x, labels=etichette)
            except ValueError as e:
                # ripiego che non dipende dall'ispezione della firma: se il
                # modello li reclama esplicitamente, si aggiungono e si riprova
                if "token_type_ids" not in str(e):
                    raise
                x = dict(x)
                x["token_type_ids"] = torch.zeros_like(x["input_ids"])
                out = modello(**x, labels=etichette)
            out.loss.backward()
            ott.step(); ott.zero_grad()
            perdite.append(out.loss.detach().item())
        dt = time.time() - t0

        picco = vram()
        c.info.update({
            "token_type_ids passati": "token_type_ids" in x,
            "passi": len(esempi),
            "loss primo -> ultimo": f"{perdite[0]:.3f} -> {perdite[-1]:.3f}",
            "secondi per passo": round(dt / len(esempi), 3),
            "VRAM di picco in training (GiB)": round(picco[2], 2) if picco else "n/d (CPU)",
        })
    return c


def check_generate_grezzo(modello, tok, seq2seq):
    """generate() semplice, senza outlines e senza vincoli. La bisezione.

    Finora outlines girava per primo e, fallendo, corrompeva il contesto CUDA:
    non si e' quindi mai osservata una generazione normale su contesto pulito.
    Senza questo controllo non si puo' distinguere "il modello non genera" da
    "la libreria rompe il modello", che portano a rimedi opposti.

    Volutamente minimo: pochi token, un solo sogno, nessuno schema.
    """
    c = Check("generate semplice (senza vincoli)")
    with c:
        import torch

        d = dreams(1)[0]
        dev = next(modello.parameters()).device
        modello.eval()
        x = tok(prompt_for(d["text"]), return_tensors="pt",
                truncation=True, max_length=512).to(dev)
        with torch.no_grad():
            o = modello.generate(**x, max_new_tokens=16, do_sample=False)
        gen = o[0] if seq2seq else o[0][x["input_ids"].shape[1]:]

        c.info.update({
            "token in ingresso": int(x["input_ids"].shape[1]),
            "token generati": int(gen.shape[-1]),
            "uscita": tok.decode(gen, skip_special_tokens=True)[:120],
            "dimensione dei logit": int(modello.get_output_embeddings().weight.shape[0])
            if modello.get_output_embeddings() is not None else "n/d",
            "vocab del tokenizer": len(tok),
        })
    return c


def check_salute_logit(modello, tok, seq2seq):
    """I logit sono sani, e reggono una softmax in fp16 dopo il mascheramento?

    multinomial va in assert quando la distribuzione contiene NaN o somma
    zero. Il decoding vincolato mette a -inf i token non ammessi, e in fp16 la
    softmax su 262k logit quasi tutti a -inf puo' andare in underflow a zero
    anche quando la maschera e' legittima. Qui si misura, invece di dedurlo da
    un assert asincrono.
    """
    c = Check("salute dei logit")
    with c:
        import torch

        d = dreams(1)[0]
        dev = next(modello.parameters()).device
        x = tok(prompt_for(d["text"]), return_tensors="pt",
                truncation=True, max_length=512).to(dev)

        # Un encoder-decoder non puo' fare un forward con i soli input_ids: il
        # decoder ha bisogno di sapere da dove partire. generate() lo aggiunge
        # da se', una chiamata diretta al forward no.
        if seq2seq:
            cfg = modello.config
            avvio = (getattr(cfg, "decoder_start_token_id", None)
                     or getattr(cfg, "bos_token_id", None)
                     or getattr(cfg, "pad_token_id", None) or 0)
            x = dict(x)
            x["decoder_input_ids"] = torch.tensor([[avvio]], device=dev)

        with torch.no_grad():
            logit = modello(**x).logits[0, -1].float()

        # si simula il mascheramento del vincolo: tutto -inf tranne pochi token
        ammessi = torch.topk(logit, 12).indices
        mascherati = torch.full_like(logit, float("-inf"))
        mascherati[ammessi] = logit[ammessi]

        p16 = torch.softmax(mascherati.half(), dim=-1)
        p32 = torch.softmax(mascherati, dim=-1)

        malati = bool(torch.isnan(logit).any() or torch.isinf(logit).any())
        c.info.update({
            "dimensione dei logit": int(logit.shape[-1]),
            "vocab del tokenizer": len(tok),
            "dtype": DTYPE,
            "quantizzazione": QUANT,
            "logit con NaN o inf": malati,
            "intervallo dei logit": "nan" if malati else f"[{logit.min():.1f}, {logit.max():.1f}]",
            "somma della softmax in fp16": float(p16.sum()),
            "somma della softmax in fp32": float(p32.sum()),
        })

        # Due guasti distinti che vanno tenuti separati, perche' hanno rimedi
        # opposti. Se i logit sono gia' NaN il modello e' numericamente rotto e
        # ogni misura a valle e' priva di senso, greedy compreso: produrrebbe
        # output ben formati a partire da niente. Se invece i logit sono sani e
        # solo la softmax in fp16 degenera, il problema e' il campionamento.
        if malati:
            c.ok = False
            c.errore = (
                f"il modello produce logit NaN (quantizzazione {QUANT}, dtype {DTYPE}): "
                "e' rotto numericamente, e ogni risultato a valle e' privo di "
                "significato, greedy compreso. "
                + ("L'int8 calcola in fp16 per costruzione e non espone un compute "
                   "dtype: provare --quant nf4, che permette il calcolo in bf16."
                   if QUANT == "int8" else
                   "Provare --quant none per stabilire se la causa e' la "
                   "quantizzazione o il modello."))
        elif bool(torch.isnan(p16).any() or p16.sum() <= 0):
            c.ok = False
            c.errore = ("logit sani ma softmax degenere in fp16 dopo il mascheramento: "
                        "e' la condizione che manda multinomial in assert. Il greedy la "
                        "evita perche' non campiona")
    return c


def check_constrained(modello, tok, seq2seq):
    """Decoding vincolato sullo schema HVdC, senza alcun addestramento.

    L'unica domanda e' se esce JSON valido: il contenuto sara' privo di senso,
    il modello non ha mai visto il compito. Si provano due backend e si
    registra quale regge, perche' il ripiego va scelto ora (F3: imporre il
    formato non e' gratis, quindi serve sapere quali strade esistono).
    """
    c = Check("decoding vincolato")
    with c:
        from hvdc.spike.schema import schema_for

        esempi = dreams(N_GEN_DREAMS)
        esiti, backend_usato, errori = [], None, {}

        # --- backend 1: outlines
        try:
            import outlines
            m = outlines.from_transformers(modello, tok)
            for d in esempi:
                S = schema_for(bool(d["is_9_category_only"]))
                testo = m(prompt_for(d["text"]), S,
                          max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                esiti.append((d["dream_id"], str(testo)))
            from importlib.metadata import version as _v
            backend_usato = f"outlines {_v('outlines')}"
        except Exception as e:
            errori["outlines"] = f"{type(e).__name__}: {e}"[:300]
            # il traceback per intero: troncarlo buttava via proprio la parte
            # che dice dove si rompe
            c.info["traceback di outlines"] = traceback.format_exc()[-2500:]

        # Se il primo backend ha ucciso il contesto CUDA, il fallback girerebbe
        # su una GPU inservibile e il suo traceback coprirebbe quello della
        # causa vera. Meglio fermarsi e restituire l'errore di outlines.
        if contesto_cuda_morto(errori.get("outlines")):
            raise RuntimeError(
                "outlines ha innescato un errore CUDA: il contesto e' corrotto e il "
                "fallback non viene tentato, altrimenti ne mascherebbe la causa. "
                f"Errore originale -> {errori['outlines']}")

        # --- backend 2: generazione libera con istruzione di formato
        if backend_usato is None:
            try:
                import torch
                dev = next(modello.parameters()).device
                modello.eval()
                for d in esempi:
                    S = schema_for(bool(d["is_9_category_only"]))
                    p = (prompt_for(d["text"])
                         + "\nSchema: " + json.dumps(S.model_json_schema()["properties"]))
                    x = tok(p, return_tensors="pt", truncation=True, max_length=1024).to(dev)
                    with torch.no_grad():
                        o = modello.generate(**x, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                    gen = o[0] if seq2seq else o[0][x["input_ids"].shape[1]:]
                    esiti.append((d["dream_id"], tok.decode(gen, skip_special_tokens=True)))
                backend_usato = "nessun vincolo (solo istruzione di formato)"
            except Exception as e:
                errori["generate"] = f"{type(e).__name__}: {e}"[:300]
                raise RuntimeError(f"nessun backend di generazione funziona: {errori}")

        # con il vincolo attivo ci si aspetta 5/5 per costruzione: ogni
        # fallimento va guardato, perche' il sospetto e' il troncamento a
        # MAX_NEW_TOKENS a struttura aperta, non un difetto del vincolo
        validi, non_validi = 0, []
        for did, s in esiti:
            try:
                json.loads(s if s.strip().startswith("{") else s[s.find("{"):s.rfind("}") + 1])
                validi += 1
            except Exception as e:
                n_tok = len(tok(s)["input_ids"])
                non_validi.append(
                    f"{did}: {type(e).__name__}, {n_tok} token"
                    + (" (AL LIMITE: probabile troncamento)" if n_tok >= MAX_NEW_TOKENS else "")
                    + f" -- {s[:120]!r}")

        c.info.update({
            "backend": backend_usato,
            "backend falliti": errori or "nessuno",
            "JSON valido": f"{validi}/{len(esiti)}",
            "max_new_tokens": MAX_NEW_TOKENS,
            "token per output": [len(tok(s)["input_ids"]) for _, s in esiti],
            "output non validi": non_validi or "nessuno",
            "primo output (200 char)": esiti[0][1][:200] if esiti else "-",
        })
        # outlines assente non e' un fallimento dello spike, ma va segnalato:
        # senza vincolo, il contributo sul constrained decoding va ripensato
        if backend_usato and backend_usato.startswith("nessun vincolo"):
            c.ok = False
            c.errore = "il vincolo non e' stato applicato: nessun backend disponibile"
    return c


def check_latency(modello, tok, seq2seq):
    """Costo del vincolo, separando la costruzione dell'automa dalla generazione.

    Le prime misure davano 1,08x, 1,37x e 5,88x sugli stessi tre modelli: non
    era varianza. outlines costruisce l'automa alla prima chiamata, e quel
    costo fisso finiva diviso per i pochi token che il vincolo lascia produrre
    -- 25 contro 771 nel caso peggiore. Attribuiva alla generazione un lavoro
    di preparazione.

    Qui la prima chiamata e' un riscaldamento: si cronometra a parte e si
    esclude dal conteggio. Cio' che resta e' confrontabile, e la costruzione
    dell'automa viene riportata per quello che e' -- un costo una tantum, che
    in produzione si paga una volta per schema e non per sogno.
    """
    c = Check("latenza vincolato vs libero")
    with c:
        import torch
        from hvdc.spike.schema import schema_for

        esempi = dreams(3)
        dev = next(modello.parameters()).device
        modello.eval()

        def libera(d):
            x = tok(prompt_for(d["text"]), return_tensors="pt",
                    truncation=True, max_length=1024).to(dev)
            with torch.no_grad():
                o = modello.generate(**x, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            return o.shape[-1] if seq2seq else o.shape[-1] - x["input_ids"].shape[1]

        libera(esempi[0])                       # riscaldamento, non cronometrato
        t0, token_liberi = time.time(), 0
        for d in esempi:
            token_liberi += libera(d)
        s_libero = time.time() - t0
        ms_lib = 1000 * s_libero / max(token_liberi, 1)

        c.info["libero: s/sogno"] = round(s_libero / len(esempi), 2)
        c.info["libero: token generati"] = int(token_liberi)
        c.info["libero: ms/token"] = round(ms_lib, 1)

        try:
            import outlines
            m = outlines.from_transformers(modello, tok)

            # prima chiamata: include la costruzione dell'automa
            t0 = time.time()
            primo = m(prompt_for(esempi[0]["text"]),
                      schema_for(bool(esempi[0]["is_9_category_only"])),
                      max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            s_prima = time.time() - t0

            t0, token_vincolati = time.time(), 0
            for d in esempi:
                s = m(prompt_for(d["text"]), schema_for(bool(d["is_9_category_only"])),
                      max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                token_vincolati += len(tok(str(s))["input_ids"])
            s_vincolato = time.time() - t0
            ms_vin = 1000 * s_vincolato / max(token_vincolati, 1)

            c.info["vincolato: s/sogno"] = round(s_vincolato / len(esempi), 2)
            c.info["vincolato: token generati"] = int(token_vincolati)
            c.info["vincolato: ms/token"] = round(ms_vin, 1)
            c.info["OVERHEAD DEL VINCOLO (per token)"] = f"{ms_vin / ms_lib:.2f}x"
            c.info["costruzione dell'automa (s, una tantum)"] = round(
                max(s_prima - s_vincolato / len(esempi), 0), 1)
            c.info["nota"] = ("prima chiamata esclusa dal cronometro; i s/sogno non "
                              "sono l'overhead, perche' il libero non si ferma mai")
            if token_vincolati < 40:
                c.info["ATTENZIONE"] = (
                    f"solo {token_vincolati} token vincolati in 3 sogni: il ms/token "
                    "resta dominato dai costi fissi e va preso come ordine di "
                    "grandezza, non come misura")
        except Exception as e:
            c.info["vincolato"] = f"non misurato: {type(e).__name__}: {e}"[:200]
    return c


def check_regex_ladder(modello, tok, seq2seq):
    """Quale costrutto di regex outlines accetta su questo tokenizer?

    La prima esecuzione ha dato "The vocabulary provided is incompatible with
    the regex" su una regex scritta a mano, mentre il percorso JSON-schema
    funzionava sullo stesso modello. Non e' quindi l'architettura a non essere
    vincolabile: e' quella regex. Questa scala va dal banale al completo e dice
    dove si rompe, invece di lasciare un KO senza diagnosi.
    """
    c = Check("scala diagnostica delle regex")
    with c:
        import outlines
        from hvdc.spike.schema import CHAR_PATTERN

        interno = CHAR_PATTERN.strip("^$")
        scala = [
            ("cifre", r"[0-9]{3}"),
            ("lettere", r"[A-Z]{4}"),
            ("un codice char", interno),
            ("graffe letterali", r'\{"a": [0-9]\}'),
            ("stringa fra virgolette", r'"[A-Z]{4}"'),
            ("lista di un codice", r'\["(?:' + interno + r')"\]'),
            ("oggetto completo", r'\{"char": \["(?:' + interno + r')"\]\}'),
        ]

        d = dreams(1)[0]
        m = outlines.from_transformers(modello, tok)
        esiti = {}
        for nome, pattern in scala:
            try:
                s = m(prompt_for(d["text"]), outlines.types.Regex(pattern),
                      max_new_tokens=48, do_sample=False)
                esiti[nome] = f"ok -> {str(s)[:40]!r}"
            except Exception as e:
                esiti[nome] = f"KO: {type(e).__name__}: {e}"[:130]

        c.info.update(esiti)
        passati = [n for n, v in esiti.items() if v.startswith("ok")]
        c.info["riepilogo"] = f"{len(passati)}/{len(scala)} accettati: {passati}"
        if not passati:
            c.ok = False
            c.errore = "outlines non accetta alcuna regex su questo tokenizer"
    return c


def check_bounded_schema(modello, tok, seq2seq):
    """Il vincolo espresso DENTRO lo schema, non come regex a parte.

    E' la strada suggerita dall'esito precedente: il percorso JSON-schema
    funziona gia', quindi si mette il pattern sui valori e un tetto sulla
    lista e si lascia che outlines derivi la regex da se'. Se questo passa,
    il vincolo grammaticale e' praticabile e la scelta se adottarlo diventa
    una domanda di merito, rimandata alla Sessione 13.
    """
    c = Check("schema limitato (pattern + tetto)")
    with c:
        import outlines
        from hvdc.spike.schema import CharLimitato, CHAR_PATTERN, MAX_CODICI

        esempi = dreams(N_GEN_DREAMS)
        m = outlines.from_transformers(modello, tok)
        esiti = [(d["dream_id"],
                  str(m(prompt_for(d["text"]), CharLimitato,
                        max_new_tokens=MAX_NEW_TOKENS, do_sample=False)))
                 for d in esempi]

        validi, conformi, problemi = 0, 0, []
        for did, s in esiti:
            try:
                obj = json.loads(s)
                validi += 1
                CharLimitato.model_validate(obj)
                conformi += 1
            except Exception as e:
                problemi.append(f"{did}: {type(e).__name__} -- {s[:100]!r}")

        c.info.update({
            "pattern": CHAR_PATTERN,
            "tetto sulla lista": MAX_CODICI,
            "JSON valido": f"{validi}/{len(esiti)}",
            "conformi allo schema": f"{conformi}/{len(esiti)}",
            "token per output": [len(tok(s)["input_ids"]) for _, s in esiti],
            "problemi": problemi or "nessuno",
            "primo output": esiti[0][1][:160] if esiti else "-",
        })
        # il punto e' la terminazione: con un linguaggio finito non deve piu'
        # esistere un output che tocca il limite a struttura aperta
        if validi < len(esiti):
            c.ok = False
            c.errore = "il vincolo limitato non termina ovunque: F12 non e' risolto"
    return c


# --- la sequenza dei controlli ----------------------------------------------
#
# A livello di modulo e non dentro run_model, cosi' e' ispezionabile da un
# test. Serve: una riscrittura di check_latency aveva cancellato due funzioni
# che stavano nel mezzo del blocco sostituito, e il guasto e' emerso solo su
# GPU dopo aver scaricato 22 GiB di pesi, perche' nessun test le nominava.
SEQUENZA = (
    (check_coerenza_tokenizer, "coerenza tokenizer/modello"),
    (check_generate_grezzo, "generate semplice (senza vincoli)"),
    (check_salute_logit, "salute dei logit"),
    (check_constrained, "decoding vincolato"),
    (check_bounded_schema, "schema limitato (pattern + tetto)"),
    (check_regex_ladder, "scala diagnostica delle regex"),
    (check_latency, "latenza vincolato vs libero"),
    (check_lora_training, "LoRA + passi di training"),
)

#: colonne della tabella riassuntiva, nell'ordine di esecuzione
NOMI_CONTROLLI = ["accesso al repo", "caricamento a 8 bit"] + [n for _, n in SEQUENZA]


# --- orchestrazione ---------------------------------------------------------

def run_model(chiave, proxy=False):
    repo, revisione = HF_MODELS[chiave], HF_REVISIONS[chiave]
    if proxy:
        if chiave not in PROXY:
            raise SystemExit(
                f"--proxy non ammesso per {chiave}: le taglie piccole di questa famiglia "
                f"sono una classe di architettura diversa, quindi il risultato non "
                f"trasferirebbe. Ammesso solo per: {sorted(PROXY)}"
            )
        repo, revisione = PROXY[chiave]

    print(f"\n{'='*70}\n{chiave}  ->  {repo}  @ {(revisione or 'main')[:12]}"
          f"{'  [PROXY]' if proxy else ''}\n{'='*70}")

    controlli = [check_repo(chiave, repo, revisione)]
    print(f"  [{'ok' if controlli[-1].ok else 'KO'}] {controlli[-1].nome}")

    c_load, modello, tok = check_load(chiave, repo, revisione)
    controlli.append(c_load)
    print(f"  [{'ok' if c_load.ok else 'KO'}] {c_load.nome}")

    if modello is not None:
        seq2seq = bool(c_load.info.get("encoder-decoder"))
        # la generazione va misurata prima di attaccare LoRA e ottimizzatore,
        # altrimenti la VRAM del training inquina la latenza
        morto = False
        for f, nome in SEQUENZA:
            if morto:
                c = Check(nome)
                c.saltato = True
                c.errore = "non eseguito: contesto CUDA corrotto da un errore precedente"
                controlli.append(c)
                print(f"  [--] {c.nome}: saltato")
                continue
            c = f(modello, tok, seq2seq)
            controlli.append(c)
            print(f"  [{'ok' if c.ok else 'KO'}] {c.nome}"
                  + (f"  <- {c.errore}" if c.errore else ""))
            if contesto_cuda_morto(c.errore):
                morto = True
                print("  contesto CUDA corrotto: i controlli restanti sono saltati, "
                      "non falliti. Rieseguire con --debug-cuda per il traceback vero.")
        del modello
        reset_vram()
    else:
        print("  modello non caricato: controlli successivi saltati")

    return {"chiave": chiave, "repo": repo, "revisione": revisione,
            "proxy": proxy, "controlli": controlli}


def ambiente():
    d = {"quando (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
         "python": platform.python_version(), "os": platform.platform()}
    try:
        import torch
        d["torch"] = torch.__version__
        d["cuda"] = torch.version.cuda or "assente"
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            d["GPU"] = f"{p.name}, {p.total_memory / 2**30:.1f} GiB"
            d["n GPU"] = torch.cuda.device_count()
            d["bf16 supportato"] = torch.cuda.is_bf16_supported()
        else:
            d["GPU"] = "NESSUNA (esecuzione su CPU: le misure di VRAM non hanno senso)"
    except ImportError:
        d["torch"] = "assente"
    # outlines non espone __version__: leggerlo soltanto da li' lo faceva
    # risultare assente mentre era installato e funzionante.
    from importlib.metadata import version, PackageNotFoundError
    for m in ("transformers", "peft", "bitsandbytes", "accelerate", "outlines"):
        try:
            d[m] = version(m)
        except PackageNotFoundError:
            try:
                d[m] = __import__(m).__version__
            except Exception:
                d[m] = "assente"
        except Exception as e:
            d[m] = f"presente, versione ignota ({type(e).__name__})"
    return d


def scrivi_report(risultati, env):
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "feasibility_spike.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Feasibility spike\n\n")
        f.write("Generato da `python -m hvdc.spike.feasibility`. Non modificare a mano: "
                "e' rigenerato a ogni esecuzione.\n\n")

        f.write("## Ambiente\n\n| | |\n|---|---|\n")
        for k, v in env.items():
            f.write(f"| {k} | {v} |\n")

        f.write("\n## Esito per modello\n\n| modello | ")
        nomi = NOMI_CONTROLLI
        f.write(" | ".join(nomi) + " |\n|" + "---|" * (len(nomi) + 1) + "\n")
        for r in risultati:
            per_nome = {c.nome: c for c in r["controlli"]}
            celle = []
            for n in nomi:
                c = per_nome.get(n)
                if c is None:
                    celle.append("-")
                elif c.saltato:
                    celle.append("*saltato*")
                else:
                    celle.append("ok" if c.ok else "**KO**")
            eti = r["chiave"] + (" *(proxy)*" if r["proxy"] else "")
            f.write(f"| {eti} | " + " | ".join(celle) + " |\n")

        for r in risultati:
            f.write(f"\n## {r['chiave']}"
                    + (" - proxy, non il checkpoint reale" if r["proxy"] else "") + "\n\n")
            f.write(f"`{r['repo']}` @ `{(r['revisione'] or 'main')[:12]}`  \n")
            par = ("vedi 'parametri caricati' sotto" if r["proxy"]
                   else f"{HF_PARAMS.get(r['chiave'], 0) / 1e9:.2f} G")
            f.write(f"gated: {HF_GATED.get(r['chiave'], '?')} | parametri: {par}\n\n")
            for c in r["controlli"]:
                stato = "SALTATO" if c.saltato else ("ok" if c.ok else "FALLITO")
                f.write(f"### {c.nome} - {stato} ({c.secondi:.1f} s)\n\n")
                if c.errore:
                    f.write(f"```\n{c.errore}\n```\n\n")
                for k, v in c.info.items():
                    if k == "traceback":
                        f.write(f"<details><summary>traceback</summary>\n\n```\n{v}\n```\n\n</details>\n\n")
                    else:
                        f.write(f"- **{k}**: {v}\n")
                f.write("\n")
    print(f"\nreport scritto in {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(HF_MODELS),
                    choices=list(HF_MODELS), help="quali modelli provare")
    ap.add_argument("--proxy", action="store_true",
                    help="usa la taglia minima della stessa classe (solo t5gemma2)")
    ap.add_argument("--debug-cuda", action="store_true",
                    help="esecuzione sincrona dei kernel: i traceback puntano alla "
                         "riga vera invece che a una successiva. Rallenta, si usa "
                         "solo per diagnosticare un assert lato device")
    ap.add_argument("--single-gpu", action="store_true",
                    help="tiene tutti i pesi sulla prima scheda invece di lasciare "
                         "che accelerate li spezzi. L'int8 con i layer distribuiti "
                         "su schede diverse e' una causa nota di assert lato device")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"],
                    help="dtype delle attivazioni. I Gemma sono addestrati in "
                         "bfloat16 e in float16 possono produrre logit NaN; "
                         "float32 serve a escludere la quantizzazione")
    ap.add_argument("--quant", default="int8", choices=["int8", "nf4", "none"],
                    help="schema di quantizzazione. int8 calcola in fp16 per "
                         "costruzione; nf4 permette il calcolo in bf16; none "
                         "stabilisce il riferimento senza quantizzazione")
    a = ap.parse_args(argv)

    global DTYPE
    DTYPE = a.dtype
    global QUANT
    QUANT = a.quant
    if QUANT == "int8":
        print("ATTENZIONE: --quant int8 calcola in fp16 a prescindere da --dtype")

    if a.single_gpu:
        global DEVICE_MAP
        DEVICE_MAP = {"": 0}
        print("device_map={'': 0}: tutti i pesi sulla prima scheda")

    if a.debug_cuda:
        # deve avvenire prima che torch inizializzi CUDA
        import os
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
        os.environ["TORCH_USE_CUDA_DSA"] = "1"
        print("CUDA_LAUNCH_BLOCKING=1: sincrono, piu' lento ma diagnosticabile")

    env = ambiente()
    print("Ambiente:")
    for k, v in env.items():
        print(f"  {k:<22} {v}")
    if "NESSUNA" in str(env.get("GPU", "")):
        print("\n  ATTENZIONE: nessuna GPU. Lo spike gira, ma VRAM e latenza "
              "non sono interpretabili.")

    risultati = [run_model(m, a.proxy) for m in a.models]
    scrivi_report(risultati, env)

    ko = [(r["chiave"], c.nome) for r in risultati for c in r["controlli"] if not c.ok]
    print(f"\n{'='*70}")
    if ko:
        print(f"{len(ko)} controlli falliti:")
        for m, n in ko:
            print(f"  {m}: {n}")
    else:
        print("tutti i controlli superati")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
