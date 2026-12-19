---
name: hvdc-dream-coder
description: >
  Apply this skill whenever the user provides a dream report (in English) and wants it
  coded using the Hall/Van de Castle (HVdC) system for quantitative dream content analysis.
  Triggers include: "code this dream", "apply HVdC", "dream content analysis",
  "classify this dream report", or any request to analyze a dream narrative using
  a structured coding system. Output is always a structured JSON object with all
  applicable HVdC category codes. Always use this skill even if the dream is short
  or seems simple — every dream deserves a full coding attempt.
---

# HVdC Dream Content Analysis Skill

## Overview

This skill codes a dream report using the Hall/Van de Castle (HVdC) system and returns
a structured JSON with codes for each applicable category.

**Always read `/references/hvdc-manual.md`** before coding any dream — it contains the
complete rules, subclasses, and syntax for every category.

---

## Workflow

1. **Read** the full dream report carefully.
2. **Load** the reference manual at `references/hvdc-manual.md`.
3. **Code each category** in order: CHAR → AGG → FRI → SEX → EMOT → MF → MOD → OBJ → ACT → SET → SUCC → GF → FAIL.
4. **Apply all relevant rules** — if uncertain, refer back to the manual.
5. **Output** a JSON object following the schema below.

> ⚠️ **CRITICAL OUTPUT RULE**: Your entire response MUST be the raw JSON object and nothing else.
> - No preamble, no explanation, no markdown code fences (no ```json ... ```).
> - No trailing commentary or summary after the JSON.
> - The response starts with `{` and ends with `}`. Nothing before, nothing after.

---

## Output JSON Schema

```json
{
  "dream_id": "<optional, use 'unknown' if not provided>",
  "codes": {
    "char":  ["<code>", ...],
    "agg":   ["<code>", ...],
    "fri":   ["<code>", ...],
    "sex":   ["<code>", ...],
    "emot":  ["<code>", ...],
    "mf":    ["<code>", ...],
    "mod":   ["<code>", ...],
    "obj":   ["<code>", ...],
    "act":   ["<code>", ...],
    "set":   ["<code>", ...],
    "succ":  ["<code>", ...],
    "gf":    ["<code>", ...],
    "fail":  ["<code>", ...]
  },
  "all_codes_flat": ["<all codes in order>"],
  "n_codes": <total number of codes>
}
```

- Use `[]` for any category with no applicable codes.
- `all_codes_flat` is the concatenation of all category arrays in the order listed above.
- `n_codes` is the length of `all_codes_flat`.

---

## Key Reminders

- **Dreamer** is always coded as `D`, never as a character in CHAR.
- **Syntax for interactions** (AGG, FRI, SEX, ACT): `[Agent][Subclass][Symbol][Recipient]`
  - `>` = initiated, `R` = reciprocated, `=` = mutual, `+` = joint, `*` = self-directed
- **Unknown agent/recipient**: use `Q`
- **EMOT**: Never infer emotion from context — only code explicitly stated feelings or
  clear autonomic reactions (tears, trembling).
- **SUCC/FAIL**: Requires deliberate effort + a defined goal. Effortless outcomes → GF.
- **MF/GF**: Fatalistic events with no intent or effort. Use subclasses M1–M6 for misfortune.
- **SET**: Combine Location (I/O/A/NS) + Familiarity (F/D/G/U/Q) → e.g. `IF`, `OQ`, `IU`.
- **MOD**: Bipolar modifiers (C±, S±, A±, D±, T±, V±, L±, I±, E±), Temporal (T), Negative (N).
- **Rule A for CHAR**: Each character coded only once per dream.