"""Il testo per lo psicologo: resoconto di un sogno e profilo di un sognatore."""

from hvdc.reporting import testo as X

CODICI = {"char": ["1MKA", "1MKA", "1ANI", "9ZZZ"], "agg": ["7>|1MKA|D"], "emot": ["AP|D"],
          "set": ["IF"]}


def test_resoconto_con_evidenze_e_affidabilita():
    ev = [{"category": "char", "code": "1MKA", "evidence_spans": ["friend"]},
          {"category": "char", "code": "1MKA", "evidence_spans": ["Marco"]},
          {"category": "agg", "code": "7>|1MKA|D", "evidence_spans": []}]
    t = X.resoconto_sogno(CODICI, ev, {"char": 0.63, "agg": 0.31})
    righe = t.splitlines()
    assert righe[0] == "Characters — model reliability: good (F1 0.63):"
    # le istanze ripetute hanno ciascuna la sua evidenza, nell'ordine
    assert '(in the text: "friend")' in righe[1] and '(in the text: "Marco")' in righe[2]
    assert "Aggression — model reliability: low (F1 0.31):" in t
    assert "in the text" not in t.split("Aggression")[1].splitlines()[1]
    assert "Settings:" in t and "Not translated (1)" in t


def test_resoconto_vuoto():
    assert X.resoconto_sogno({"char": []}) == "No codes."


def test_affidabilita():
    assert X.affidabilita(0.6) == "good (F1 0.60)"
    assert X.affidabilita(0.39) == "low (F1 0.39)"
    assert X.affidabilita(None) is None


def test_lettura_en():
    assert X.lettura_en(0.50, 0.48).startswith("in line with the norms")
    assert X.lettura_en(0.80, 0.48).startswith("higher than the norms, large difference")
    assert X.lettura_en(0.30, 0.48).startswith("lower than the norms, medium difference")


def test_profilo():
    sogni = [({"char": ["1MSA", "1MSA", "1MSA"], "agg": ["7>|D|1MSA"], "fri": [], "sex": [],
               "emot": [], "mf": [], "succ": [], "fail": [], "gf": []}, True)] * 20
    t = X.profilo_sognatore(sogni, "F", "test")
    assert t.splitlines()[0].startswith("Dream profile of test: 20 dreams")
    assert "Male characters among the men and women: 100% against 48%: higher than the norms, " \
           "large difference" in t
    # gli indici non calcolabili non compaiono
    assert "indoor" not in t
    assert all(k in X.INDICI_EN for k, _ in X.I.INDICI)


def test_caso_profilo(tmp_path, monkeypatch):
    import json

    from hvdc.reporting import caso

    f = tmp_path / "p.jsonl"
    f.write_text("\n".join(json.dumps({"dream_id": str(i), "codici": {"char": ["1FKA", "1MSA"]}})
                           for i in range(10)), encoding="utf-8")
    monkeypatch.setattr(caso, "percorso", lambda s, seme=42: f)
    monkeypatch.setattr(caso, "sogni", lambda sistema=None: [{"dream_id": str(i)} for i in range(10)])
    monkeypatch.setattr(caso, "REPORTS", tmp_path)
    t = caso.profilo("t5gemma2_v1_tapt")
    assert "10 unannotated dreams" in t and (tmp_path / "caso_barb_sanders.md").exists()
