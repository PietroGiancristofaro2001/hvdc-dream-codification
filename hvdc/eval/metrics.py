"""Suite di metriche per la codifica HVdC.

Un solo framework per tutti i modelli: baseline e fine-tuned passano da qui, cosi'
i confronti sono per costruzione omogenei.

Tre scelte che vanno dichiarate perche' cambiano i numeri:

**Aggregazione corpus-level.** TP, FP e FN sono accumulati su tutto il corpus e
la F1 di categoria si calcola una volta sola; la Macro F1 e' la media delle F1 di
categoria. La forma alternativa — F1 per sogno, poi media — assegna 1.0 quando
gold e predizione sono entrambi vuoti, e poiche' le categorie rare sono vuote
nell'80-90% dei sogni finirebbe per misurare soprattutto il silenzio corretto.
Sugli stessi dati le due differiscono di oltre il doppio.

**Semantica multiset.** I codici ripetuti dentro lo stesso sogno sono istanze
distinte (due oggetti della stessa classe, tre personaggi con lo stesso codice) e
contano separatamente. Nel gold sono il 14.8% delle occorrenze: trattarli come
insiemi ne scarterebbe 3.712.

**Categorie non annotate escluse.** MOD, OBJ, ACT e SET si valutano solo sui sogni
che le annotano. Un'etichetta assente non e' un'etichetta negativa.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from hvdc.config import CATEGORIES, CATEGORIES_13_ONLY
from hvdc.eval.codes import COMPONENTS, DREAMER, OUTCOME_CATEGORIES, UNKNOWN, parse, split_actor


# --- primitive --------------------------------------------------------------

@dataclass
class PRF:
    """Accumulatore di true/false positive e false negative."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    n_dreams: int = 0

    def add(self, gold, pred) -> "PRF":
        """Aggiunge un confronto fra due liste, con semantica multiset."""
        g, p = Counter(gold), Counter(pred)
        common = sum((g & p).values())
        self.tp += common
        self.fp += sum(p.values()) - common
        self.fn += sum(g.values()) - common
        self.n_dreams += 1
        return self

    def merge(self, other: "PRF") -> "PRF":
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.n_dreams += other.n_dreams
        return self

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def agreement(self) -> float:
        """La "percentage of perfect agreement" di Hall e Van de Castle: accordi su
        accordi piu' disaccordi, contando solo cio' che almeno uno dei due ha
        codificato (Domhoff 1996, cap. 2). Con il gold al posto del secondo
        codificatore e' TP / (TP + FP + FN), cioe' F1 / (2 - F1)."""
        d = self.tp + self.fp + self.fn
        return self.tp / d if d else 0.0

    @property
    def support(self) -> int:
        """Numero di codici gold: quanti ce n'erano da trovare."""
        return self.tp + self.fn

    @property
    def has_data(self) -> bool:
        """Se la F1 e' definita.

        Serve un codice gold da trovare oppure una predizione da giudicare. Una
        categoria in cui non compare nulla, ne' nel gold ne' nelle predizioni, non
        ha una F1: va esclusa dalla media, non contata come zero.
        """
        return bool(self.tp or self.fp or self.fn)

    def as_dict(self) -> dict:
        return {
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "agreement": round(self.agreement, 6),
            "support": self.support,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "n_dreams": self.n_dreams,
        }


def annotated_categories(is_9_cat: bool) -> list[str]:
    """Le categorie effettivamente etichettate per un sogno."""
    return [c for c in CATEGORIES if not (is_9_cat and c in CATEGORIES_13_ONLY)]


# --- metriche strutturali ---------------------------------------------------

def _component_values(category: str, component: str, codes: list[str], side: str) -> list[str]:
    """Estrae i valori di un componente dai codici di una categoria.

    Un codice predetto non parsabile non ha componenti, ma resta un errore: gli si
    assegna un valore sentinella irripetibile, cosi' conta come falso positivo
    invece di sparire. Sul lato gold il caso non si presenta (la grammatica copre
    il 100% del corpus), ma la simmetria e' mantenuta.
    """
    out = []
    for i, raw in enumerate(codes):
        c = parse(category, raw)
        if not c.valid:
            out.append(f"\x00{side}{i}")
            continue
        v = c.component(component)
        if v is not None:
            out.append(v)
    return out


# --- credito parziale -------------------------------------------------------

def _similarity(category: str, a: str, b: str) -> float:
    """Frazione di componenti in accordo fra due codici della stessa categoria."""
    if category in OUTCOME_CATEGORIES:
        # succ/gf/fail sono un elenco di personaggi: il credito parziale sta
        # nell'aver individuato alcuni degli attori coinvolti (`D+2FDA` vs `D`)
        sa, sb = set(split_actor(a)), set(split_actor(b))
        return len(sa & sb) / len(sa | sb) if sa | sb else 0.0
    comps = COMPONENTS.get(category)
    # gli oggetti hanno componenti strutturali dal 2026-10-31, ma la F1 rilassata
    # resta quella di prima: cambiarla in silenzio cambierebbe un numero gia' riportato
    if not comps or category == "obj":
        return 1.0 if a == b else 0.0
    ca, cb = parse(category, a), parse(category, b)
    if not (ca.valid and cb.valid):
        return 1.0 if a == b else 0.0
    return sum(ca.component(k) == cb.component(k) for k in comps) / len(comps)


def relaxed_score(category: str, gold: list[str], pred: list[str]) -> float:
    """Credito parziale totale fra due liste, via matching ottimale.

    Ogni predizione e' accoppiata ad al piu' un codice gold massimizzando
    l'accordo complessivo fra componenti. Il matching ungherese, a differenza di
    quello greedy, e' ottimale e non dipende dall'ordine di iterazione: e'
    riproducibile fra esecuzioni diverse.
    """
    if not gold or not pred:
        return 0.0
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        m = np.array([[_similarity(category, g, p) for p in pred] for g in gold])
        rows, cols = linear_sum_assignment(-m)
        total = float(m[rows, cols].sum())
    except ImportError:  # fallback greedy deterministico
        total, used = 0.0, set()
        for p in sorted(pred):
            best, best_i = 0.0, None
            for i, g in enumerate(sorted(gold)):
                if i in used:
                    continue
                s = _similarity(category, g, p)
                if s > best:
                    best, best_i = s, i
            if best_i is not None:
                used.add(best_i)
            total += best
    return total


# --- coerenza interna (HCS) -------------------------------------------------

def consistency(codes: dict[str, list[str]]) -> tuple[int, int]:
    """Riferimenti a personaggi validi su riferimenti totali, per un sogno.

    Ogni personaggio citato in un'interazione, emozione, attivita' o esito deve
    essere il sognatore, un ignoto, oppure comparire nella lista CHAR dello stesso
    sogno. Non servono etichette gold: la metrica e' calcolabile su qualsiasi
    predizione, anche sui silver.
    """
    known = set(codes.get("char") or []) | {DREAMER, UNKNOWN}
    valid = total = 0
    for cat in CATEGORIES:
        if cat == "char":
            continue
        for raw in codes.get(cat) or []:
            c = parse(cat, raw)
            if not c.valid:
                continue  # la validita' strutturale e' misurata a parte
            for a in c.actors:
                total += 1
                valid += a in known
    return valid, total


# --- valutazione ------------------------------------------------------------

@dataclass
class Evaluation:
    """Metriche accumulate su un insieme di sogni."""

    per_category: dict[str, PRF] = field(default_factory=lambda: {c: PRF() for c in CATEGORIES})
    structural: dict[str, dict[str, PRF]] = field(
        default_factory=lambda: {c: {k: PRF() for k in ks} for c, ks in COMPONENTS.items()}
    )
    overall: PRF = field(default_factory=PRF)
    #: presenza per sogno: la categoria c'e' o no, nel gold e nella predizione.
    #: E' l'indicatore HVdC "percentuale di sogni con almeno un...", letto come
    #: classificazione: giusto anche quando il codice e' sbagliato
    presence: dict[str, PRF] = field(default_factory=lambda: {c: PRF() for c in CATEGORIES})
    #: per categoria: (credito parziale totale, codici predetti, codici gold).
    #: Accumulato sul corpus come tutto il resto: aggregare per sogno darebbe una
    #: metrica non confrontabile con la F1 esatta.
    relaxed: dict[str, list[float]] = field(default_factory=dict)

    #: il credito parziale usa un matching ottimale per sogno e categoria: e'
    #: la voce piu' costosa. Si puo' disattivare quando servono solo le F1.
    compute_relaxed: bool = True

    n_dreams: int = 0
    n_exact: int = 0
    hcs_valid: int = 0
    hcs_total: int = 0
    n_clean_dreams: int = 0
    n_parsable: int = 0
    n_predicted: int = 0
    unparsable: Counter = field(default_factory=Counter)

    def add_dream(self, gold: dict[str, list[str]], pred: dict[str, list[str]], is_9_cat: bool):
        cats = annotated_categories(is_9_cat)
        self.n_dreams += 1
        exact = True

        for cat in cats:
            g, p = gold.get(cat) or [], pred.get(cat) or []
            self.per_category[cat].add(g, p)
            self.overall.add(g, p)
            self.presence[cat].add(["c"] if g else [], ["c"] if p else [])
            if Counter(g) != Counter(p):
                exact = False

            for comp in COMPONENTS.get(cat, ()):
                self.structural[cat][comp].add(
                    _component_values(cat, comp, g, "g"),
                    _component_values(cat, comp, p, "p"),
                )
            if self.compute_relaxed and (g or p):
                acc = self.relaxed.setdefault(cat, [0.0, 0.0, 0.0])
                acc[0] += relaxed_score(cat, g, p)
                acc[1] += len(p)
                acc[2] += len(g)

            for raw in p:
                self.n_predicted += 1
                if parse(cat, raw).valid:
                    self.n_parsable += 1
                else:
                    self.unparsable[cat] += 1

        self.n_exact += exact
        v, t = consistency({c: pred.get(c) or [] for c in cats})
        self.hcs_valid += v
        self.hcs_total += t
        self.n_clean_dreams += v == t

    # --- letture ---

    @property
    def macro_f1(self) -> float:
        """Media delle F1 di categoria. Metrica primaria."""
        vals = [m.f1 for m in self.per_category.values() if m.has_data]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def presence_macro_f1(self) -> float:
        """Media delle F1 di presenza per sogno, sulle categorie con dati."""
        vals = [m.f1 for m in self.presence.values() if m.has_data]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def exact_match(self) -> float:
        return self.n_exact / self.n_dreams if self.n_dreams else 0.0

    @property
    def hcs(self) -> float:
        """Frazione di riferimenti a personaggi validi."""
        return self.hcs_valid / self.hcs_total if self.hcs_total else 1.0

    @property
    def hcs_clean_rate(self) -> float:
        """Frazione di sogni senza alcuna violazione di dipendenza."""
        return self.n_clean_dreams / self.n_dreams if self.n_dreams else 1.0

    @property
    def parse_rate(self) -> float:
        """Frazione di codici predetti conformi alla grammatica."""
        return self.n_parsable / self.n_predicted if self.n_predicted else 1.0

    def structural_macro(self, category: str) -> float:
        comps = self.structural.get(category, {})
        vals = [m.f1 for m in comps.values() if m.has_data]
        return sum(vals) / len(vals) if vals else 0.0

    def relaxed_f1(self, category: str) -> float:
        acc = self.relaxed.get(category)
        if not acc or not (acc[1] and acc[2]):
            return 0.0
        p, r = acc[0] / acc[1], acc[0] / acc[2]
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict:
        return {
            "n_dreams": self.n_dreams,
            "overall": {
                "macro_f1": round(self.macro_f1, 6),
                "micro_f1": round(self.overall.f1, 6),
                "precision": round(self.overall.precision, 6),
                "recall": round(self.overall.recall, 6),
                "exact_match": round(self.exact_match, 6),
                "hcs": round(self.hcs, 6),
                "hcs_clean_rate": round(self.hcs_clean_rate, 6),
                "parse_rate": round(self.parse_rate, 6),
                "agreement": round(self.overall.agreement, 6),
                "presence_macro_f1": round(self.presence_macro_f1, 6),
            },
            "per_category": {
                c: {**m.as_dict(), "relaxed_f1": round(self.relaxed_f1(c), 6)}
                for c, m in self.per_category.items() if m.has_data
            },
            "structural": {
                c: {
                    **{k: m.as_dict() for k, m in comps.items()},
                    "macro_f1": round(self.structural_macro(c), 6),
                }
                for c, comps in self.structural.items() if any(m.has_data for m in comps.values())
            },
            "presence": {c: m.as_dict() for c, m in self.presence.items() if m.has_data},
            "unparsable_predictions": dict(self.unparsable.most_common()),
        }


# --- incertezza ------------------------------------------------------------

def dream_counts(gold: dict, pred: dict, is_9_cat: bool) -> dict:
    """(tp, fp, fn) per categoria piu' l'exact match, per un singolo sogno.

    Precalcolarli rende il bootstrap praticabile: un ricampionamento diventa una
    somma di interi invece di una rivalutazione completa del corpus.
    """
    out, exact = {}, True
    for cat in annotated_categories(is_9_cat):
        g, p = Counter(gold.get(cat) or []), Counter(pred.get(cat) or [])
        common = sum((g & p).values())
        tp, fp, fn = common, sum(p.values()) - common, sum(g.values()) - common
        if tp or fp or fn:
            out[cat] = (tp, fp, fn)
        if g != p:
            exact = False
    return {"cats": out, "exact": exact}


def _f1(tp: int, fp: int, fn: int) -> float:
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def aggregate(counts: list[dict]) -> dict:
    """Metriche corpus-level a partire dai conteggi per sogno."""
    per_cat: dict[str, list[int]] = {}
    for c in counts:
        for cat, (tp, fp, fn) in c["cats"].items():
            a = per_cat.setdefault(cat, [0, 0, 0])
            a[0] += tp
            a[1] += fp
            a[2] += fn
    f1s = {cat: _f1(*v) for cat, v in per_cat.items()}
    tot = [sum(v[i] for v in per_cat.values()) for i in range(3)]
    return {
        "macro_f1": sum(f1s.values()) / len(f1s) if f1s else 0.0,
        "micro_f1": _f1(*tot),
        "exact_match": sum(c["exact"] for c in counts) / len(counts) if counts else 0.0,
        "per_category": f1s,
    }


def bootstrap_ci(counts: list[dict], key, n_resamples: int = 1000,
                 level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Intervallo di confidenza per una metrica, ricampionando i sogni.

    `key` estrae il valore da un risultato di `aggregate`. Ritorna
    `(valore, estremo inferiore, estremo superiore)`.

    Il ricampionamento e' **sui sogni**, non sui codici: e' il sogno l'unita'
    indipendente. Ricampionare i codici tratterebbe come indipendenti i dieci
    codici dello stesso sogno e produrrebbe un intervallo molto piu' stretto di
    quanto l'evidenza sostenga.

    Serve perche' con qualche decina di istanze positive — la condizione delle
    categorie rare in questo corpus — una F1 puntuale non distingue due modelli.
    Riportarla senza intervallo suggerirebbe una precisione inesistente.
    """
    import random

    n = len(counts)
    point = key(aggregate(counts))
    if n < 2:
        return point, point, point

    rng = random.Random(seed)
    draws = sorted(key(aggregate([counts[rng.randrange(n)] for _ in range(n)]))
                   for _ in range(n_resamples))
    lo = draws[int((1 - level) / 2 * n_resamples)]
    hi = draws[min(int((1 + level) / 2 * n_resamples), n_resamples - 1)]
    return point, lo, hi


def evaluate(pairs) -> Evaluation:
    """Valuta una sequenza di `(gold_codes, pred_codes, is_9_cat)`."""
    ev = Evaluation(compute_relaxed=False)
    for gold, pred, is_9 in pairs:
        ev.add_dream(gold, pred, is_9)
    return ev
