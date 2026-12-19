"""Spiegabilita' dei codici predetti (roadmap Sessioni 20-21, knowledge_base Task 7).

Per ogni codice predetto, quali parole del sogno lo hanno fatto scrivere al modello, e
se quella risposta e' vera. Il disegno e' deciso in `docs/knowledge_base.md`, Task 7;
qui vive solo cio' che lo realizza:

- `unita`: il bersaglio con la posizione di ogni codice, le parole del sogno, le
  perturbazioni. Niente torch: si prova sulla CPU in un istante;
- `punteggio`: il log-prob di ogni codice con teacher forcing, per molti ingressi
  perturbati insieme;
- `metodi`: occlusione, gradiente x input, attention;
- `fedelta`: comprehensiveness e sufficiency dure e soft contro il caso, la prova di
  sanita', le sonde controfattuali, la sopravvivenza alla rigenerazione;
- `run`: il job sul cluster, un sistema e un seme per volta.

Il test e' aperto dal 2026-11-09 (SBLOCCA_TEST): si prova sul dev, e sul test si misura
soltanto, una volta, come da preregistrazione.
"""
