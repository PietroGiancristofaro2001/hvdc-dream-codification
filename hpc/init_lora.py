"""L'inizializzazione degli adapter LoRA e' sempre la stessa?

    python hpc/init_lora.py gemma3 default
    python hpc/init_lora.py gemma3 esplicito

Nessun run del fine-tuning fissa un seme prima di `prepara_peft`: il primo
`torch.manual_seed` e' nel ciclo, all'inizio di ogni epoca. I pesi iniziali di
LoRA vengono quindi dal generatore di torch cosi' come lo trova il processo
dopo il caricamento del modello. Se quel generatore parte sempre dallo stesso
stato e il caricamento ne consuma sempre la stessa quantita', l'init e'
deterministico e il seme di fatto si puo' scrivere nel codice: i run della
Sessione 13 restano riproducibili col codice nuovo.

Per saperlo si guarda, non si deduce: due processi `default` devono dare la
stessa impronta, e un processo `esplicito`, che fissa a mano il seme letto nel
modo `default`, deve dare ancora quella.

Stampa una riga JSON: il seme iniziale di torch, l'impronta dello stato del
generatore prima e dopo il caricamento, e l'impronta dei pesi LoRA.
"""

import hashlib
import json
import sys

import torch


def impronta_stato():
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16]


def main(chiave, modo):
    from hvdc.finetune.train import LORA_R, alpha_di
    from hvdc.tapt.train import carica, prepara_peft

    seme = torch.initial_seed()
    if modo == "esplicito":
        seme = int(sys.argv[3])
        torch.manual_seed(seme)
    prima = impronta_stato()
    # come in `hvdc.finetune.train.addestra`: i pesi col TAPT fuso
    modello, _ = carica(chiave, da_tapt=True)
    dopo = impronta_stato()
    modello, _ = prepara_peft(chiave, modello, r=LORA_R, alpha=alpha_di(LORA_R))
    h, n, b_nulli = hashlib.sha256(), 0, True
    for nome, p in sorted(modello.named_parameters()):
        if "lora_" in nome:
            h.update(nome.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
            n += 1
            if "lora_B" in nome and p.detach().abs().max().item() != 0:
                b_nulli = False
    print(json.dumps({
        "modello": chiave, "modo": modo, "seme_iniziale_cpu": seme,
        "seme_iniziale_cuda": torch.cuda.initial_seed(),
        "stato_prima": prima, "stato_dopo_caricamento": dopo,
        "tensori_lora": n, "lora_B_nulli": b_nulli,
        "impronta_lora": h.hexdigest()[:16],
    }))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
