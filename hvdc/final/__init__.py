"""La valutazione finale (Sessione 18): generazione sul fold, tabelle, confronti.

La pipeline gira identica sul dev e sul test. Sul dev serve a provarla, prima
che conti; sul test si esegue **una volta sola**, alla Sessione 18.

Il test si apre cambiando `SBLOCCA_TEST` qui sotto, e solo qui: e' il gesto
esplicito che `CLAUDE.md` chiede, una riga sola che resta nel diff. Ogni
lettura del test nel modulo passa da questa costante.
"""

#: False fino alla Sessione 18. Cambiarla e' l'apertura del test set: aperto il
#: 2026-11-09, dopo il deposito della preregistrazione v6 su OSF (osf.io/r8jsq).
SBLOCCA_TEST = True

SPLITS = ("dev", "test")
