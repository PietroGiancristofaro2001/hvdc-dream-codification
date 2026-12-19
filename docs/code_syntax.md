# HVdC code syntax

The grammar of HVdC codes **as they actually appear in this project's data**, verified
against all 25,017 code occurrences in the gold corpus.

This document exists because three different notations for the same information circulate in
the literature, in the DreamBank export, and in the baseline outputs — and confusing them has
already caused real bugs. Anything that parses, generates, validates or scores HVdC codes
should be written against [§2](#2-the-canonical-grammar), not against the manual's notation.

**Contents** — [1. Three notations](#1-three-notations) ·
[2. The canonical grammar](#2-the-canonical-grammar) ·
[3. Notation mapping](#3-notation-mapping) ·
[4. Pitfalls](#4-pitfalls) ·
[5. Consequences for the pipeline](#5-consequences-for-the-pipeline)

---

## 1. Three notations

| | Aggression | Emotion | Misfortune |
|---|---|---|---|
| **A. UCSC / manual** — `hvdc_manual/`, the literature | `1MKA A3> D` | `AN, D` | `M1, D` |
| **B. DreamBank export** — **our gold data** | `3>\|1MKA\|D` | `AN\|D` | `1\|D` |
| **C. Claude baseline output** — varies by batch | `DA3>1FYA`, `1FSA>A7>1ISB`, `2FKA A3> D` | `AN,D`, `"AN, D"` | `M1,D` |

They carry the same information in different serializations. **Notation B is canonical for
this project**: it is what the gold labels use, therefore what models must emit and what
metrics compare. `hvdc/baseline/format.py` exists solely to map C → B.

Notation A remains the right one for prose in the thesis, since it is what the literature
uses. Notation C is not a standard: it is what one model happened to produce, and it is not
even self-consistent across batches ([§4.4](#44-the-baseline-notation-is-not-one-notation)).

---

## 2. The canonical grammar

Fields are separated by `|`. Joint characters are joined by `+` **inside** a field.

```
character   ::= count gender identity age        # 4 chars, always
            |   count "ANI"                      # animal
            |   count ("CZZ" | "CCZ")            # unidentifiable creature
            |   "D"                              # the dreamer
            |   "Q"                              # unknown / unspecified party

actor       ::= character ("+" character)*       # joint characters

interaction ::= subclass symbol "|" actor "|" actor   # directed, 3 fields
            |   subclass symbol "|" actor              # self-directed, 2 fields
```

### 2.1 Characters (CHAR)

Four positions, `[count][gender][identity][age]`. Every one of the 5,364 occurrences in the
gold corpus is exactly four characters long — there are no variable-length character codes.

| Position | Values | Meaning |
|---|---|---|
| 1 — Count / status | `1` individual · `2` group · `3` individual dead · `4` group dead · `5` individual imaginary · `6` group imaginary · `7` original form · `8` changed form | Metamorphosis uses 7/8 as a pair |
| 2 — Gender | `M` male · `F` female · `J` joint · `I` indefinite | Humans only |
| 3 — Identity | `F` father · `M` mother · `X` parents · `B` brother · `T` sister · `H` husband · `W` wife · `A` son · `D` daughter · `C` child · `I` infant · `Y` family generic · `R` relative · `K` known · `P` prominent · `O` occupational · `E` ethnic · `S` stranger · `U` uncertain | Highest familiarity wins |
| 4 — Age | `A` adult · `T` teenager · `C` child · `B` baby | Adult is the default |

**Two exceptions that do not decompose.** Animals and unidentifiable creatures keep only the
count position; the rest is a fixed, indivisible token:

```
1ANI   2ANI   4ANI   5ANI   7ANI   8ANI        animals            (240 occurrences)
1CZZ   2CZZ   7CZZ   8CZZ   2CCZ               creatures           (28 occurrences)
```

`CCZ` is not in the official rules, which know only `CZZ`; its one occurrence, `2CCZ` in
`emma_1979-015` (train), is most likely a typo in the DreamBank export. It is kept as it is:
the grammar accepts it and the gold is not rewritten, because the models were trained on it
and the dream is in neither dev nor test, so no score depends on it.

`1ANI` is **not** gender `A` + identity `N` + age `I`. Reading it positionally is a real bug,
not a theoretical one — see [§4.1](#41-animals-and-creatures-do-not-have-slots).

The dreamer is `D` and is **never** coded in CHAR. `Q` marks an unknown participant and
appears only inside interaction fields, never as a standalone character.

### 2.2 Interactions — AGG, FRI, SEX

```
[subclass][symbol] | [initiator] | [recipient]
```

The category letter (`A`/`F`/`S` in the manual's notation) is **dropped**: the category is
already known from the JSON field, so only the digit survives.

| Field | Content |
|---|---|
| 1 | Subclass digit + direction symbol, e.g. `3>` |
| 2 | Initiator — aggressor / befriender / initiator |
| 3 | Recipient — victim / befriended / recipient |

**Direction symbols** — `>` initiated · `R` reciprocated · `=` mutual · `*` self-directed.
A self-directed interaction has **two fields only**, since there is no second party: `1*|D`.

**Subclasses**

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| **AGG** | covert hostility | verbal aggression | reject, exploit, control, verbally coerce | serious threat | theft, destruction | chasing, confining | physical harm | act causing death |
| **FRI** | covert friendliness | verbal friendliness | gift or loan | assistance, rescue | shared activity | acceptable contact | long-term bond | — |
| **SEX** | fantasy | overture | kissing | non-intercourse | intercourse | — | — | — |

```
3>|1MKA|D          a known adult male rejects the dreamer
2R|D|1FKA          reciprocated verbal aggression, dreamer toward a known adult female
6=|D|1MKA          mutual acceptable physical contact
1*|D               the dreamer directs covert hostility at himself
4>|Q|D+2IUA        an unknown party threatens the dreamer together with a group
```

### 2.3 Emotions (EMOT) and Misfortune (MF)

Two fields: what happened, and to whom.

```
[code] | [actor]
```

**Emotions** — `AN` anger · `AP` apprehension · `SD` sadness · `CO` confusion · `HA` happiness.
Emotions are **never inferred from context**: only explicitly stated feelings, or definite
autonomic reactions (tears → `SD`, trembling → `AP`).

**Misfortune** — subclass digit only, the `M` prefix dropped: `1` obstacle or being lost ·
`2` falling · `3` environmental threat · `4` accident, loss, damage · `5` illness or injury ·
`6` death.

```
AP|D        the dreamer feels apprehension
HA|1MKA     a known adult male is happy
CO|D+1FKA   dreamer and a known adult female are both confused
2|D         the dreamer falls
```

### 2.4 Activities (ACT)

Non-interactive activities take two fields; interactive ones take three. **Only physical and
verbal activities can be interactive** — confirmed in the data, where three-field codes head
exclusively with `P` or `V`.

```
[class] | [actor]                        non-interactive
[class][symbol] | [initiator] | [recipient]   interactive, P and V only
```

`P` physical · `M` movement · `L` location change · `V` verbal · `E` expressive ·
`S` visual · `A` auditory · `C` thinking.

```
M|D               the dreamer walks
S|1FKA            a known adult female watches
V>|1MKA|D         a known adult male talks to the dreamer
V=|D|1MOA         the dreamer and someone in an occupational role converse
P+|D+1MKA         — see below on joint actors
```

### 2.5 Success, Failure, Good Fortune (SUCC, FAIL, GF)

A single field: the character or characters involved. No subclass, no symbol.

```
D              the dreamer
D+2FDA         the dreamer together with a group of daughters
1MFA           the dreamer's father
```

Success and failure require a **definite goal plus deliberate effort**. An effortless or
magical resolution is good fortune, not success; failing because the environment was hostile
is misfortune, not failure.

### 2.6 Modifiers (MOD), Objects (OBJ), Settings (SET)

Single tokens, no fields.

**MOD** — a scale letter plus polarity. Exactly 18 values occur, the 9 bipolar scales × 2:

| | `C` colour | `S` size | `A` age | `D` density | `T` thermal | `V` velocity | `L` linearity | `I` intensity | `E` evaluation |
|---|---|---|---|---|---|---|---|---|---|
| `+` | chromatic | large | old | full | warm | fast | straight | strong | beautiful, good |
| `-` | achromatic | small | young | empty | cool | slow | curved | weak | ugly, bad |

**OBJ** — 25 two-letter classes: architecture (`AR` residential, `AV` vocational,
`AE` entertainment, `AI` institutional, `AD` details, `AB` materials, `AM` misc),
`HH` household, `FO` food, implements (`IT` tools, `IW` weapons, `IR` recreation),
`TR` travel, `ST` streets, `RG` regions, `NA` nature, body (`BH` head, `BE` extremities,
`BT` torso, `BA` anatomy, `BS` sex), `CL` clothing, `CM` communication, `MO` money,
`MS` miscellaneous.

**SET** — location + familiarity. Location: `I` indoor, `O` outdoor, `A` ambiguous.
Familiarity: `F` familiar, `D` distorted, `G` geographical, `U` unfamiliar, `Q` questionable.
Plus the standalone `NS` when no setting is described. 16 combinations occur.

---

## 3. Notation mapping

| Category | Manual (A) | Gold export (B) |
|---|---|---|
| CHAR | `1MKA` | `1MKA` — identical |
| AGG | `1MKA A3> D` | `3>\|1MKA\|D` |
| FRI | `D F6= 1MKA` | `6=\|D\|1MKA` |
| SEX | `1MKA S3> D` | `3>\|1MKA\|D` |
| EMOT | `AN, D` | `AN\|D` |
| MF | `M2, D` | `2\|D` |
| ACT | `DV= 1MOA` | `V=\|D\|1MOA` |
| SUCC / FAIL / GF | `SU, D` | `D` |
| MOD / OBJ / SET | `S+` / `HH` / `IF` | identical |

Three systematic transformations take A to B:

1. **The category letter is dropped** from AGG, FRI, SEX and MF — the JSON field already
   says which category it is. The letter belongs to our manual summary, which the baseline
   skill was built from; the official rules online write the interaction without it,
   `1MKA 3> D` (checked 2026-10-31 on <https://dreams.ucsc.edu/Coding/>).
2. **The field order is rearranged**: the manual puts the initiator first and the subclass in
   the middle; the export puts subclass and symbol first, then the participants.
3. **`,` and adjacency become `|`**, making the code unambiguously splittable.

---

## 4. Pitfalls

### 4.1 Animals and creatures do not have slots

`1ANI` decomposed positionally yields gender `A`, identity `N`, age `I` — none of which
exist in the schema. This contaminates any slot-level analysis and any partial-credit metric
that scores character positions independently. Filter on `code[1:] in {"ANI", "CZZ", "CCZ"}`
before decomposing.

### 4.2 A four-character code is not necessarily a character

Character codes are four characters long, but so is `2FKA` inside an interaction field and so
are other tokens. Recognizing characters by length alone is fragile; match the grammar in
[§2.1](#21-characters-char) instead.

### 4.3 Field count varies within a category

AGG, FRI and SEX have three fields when directed and **two** when self-directed (`1*|D`).
ACT has two fields when non-interactive and three when interactive. Code that assumes a fixed
field count silently mishandles these.

### 4.4 The baseline notation is not one notation

Claude's outputs vary **across batches**: `DA3>1FYA` in some, `1FSA>A7>1ISB` in others,
`2FKA A3> D` with embedded spaces elsewhere, and at least one batch omitting a participant
entirely. Emotions appear as `AN,D` and as `"AN, D"`. This is the format drift documented in
[`knowledge_base.md` §5.2](knowledge_base.md#52-diagnostic-findings), and it is why the
fine-tuned models use constrained decoding.

### 4.5 Documented but absent from the data

Three constructs appear in the manual and **never once** in the gold export. A model should
not emit them, and the constrained-decoding schema should not permit them:

| Construct | Manual | Gold corpus |
|---|---|---|
| Consequence codes in parentheses — `(M)`, `(FL)`, `(GF)`, `(SU)`, `(F)`, `(A)` | Documented for SUCC / FAIL / MF / GF | **0 occurrences** |
| Temporal modifier `T` without polarity | Documented under MOD | **0** — every `T` in the data is thermal, `T+` or `T-` |
| Negative modifier `N` | Documented under MOD | **0 occurrences** |
| The `{` linker for multiple subclasses | Documented for AGG / FRI / SEX | **0 occurrences** |

Whether the export omits them or the annotators never used them is an open question worth a
line in the thesis. Either way, they are outside the target output space.

---

## 5. Consequences for the pipeline

**Constrained decoding (Task 5).** This grammar is what the Outlines schema should encode.
Going beyond `List[str]` — `Literal[...]` for the closed sets (MOD's 18 values, OBJ's 25,
SET's 16, the emotion classes) and a regex for the interaction structure — makes whole
classes of error unrepresentable rather than merely penalized.

**Structural metrics (Task 6).** Component-level scoring must decompose according to
[§2](#2-the-canonical-grammar): the four character positions separately, and subclass /
symbol / initiator / recipient separately for interactions — while excluding the animal and
creature codes of [§4.1](#41-animals-and-creatures-do-not-have-slots) from positional
scoring.

**Consistency checking (Task 4).** The dependency rule is precise: every character token
appearing in an interaction, emotion, activity or outcome field must either be `D`, be `Q`,
or appear in that dream's `char` list. Joint actors must be split on `+` and each part
checked. This is the HVdC Consistency Score, and it needs no gold labels — which is what
makes it usable as a filter on silver predictions.

**Validating augmented examples (Task 0.5).** The rule-based checker verifies exactly this
grammar plus the dependency rule above.
