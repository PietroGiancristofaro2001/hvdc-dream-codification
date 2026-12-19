"""La valutazione intrinseca sul silver (Sessione 19): misure e report, senza GPU."""

import json

from hvdc.final import silver as X


def test_misure():
    p = {"a": {"codici": {"char": ["1MKA"], "emot": ["AP|D"]}, "grezzo": '{"char": ["1MKA"]}'},
         "b": {"codici": {"char": ["1MKA"], "agg": ["7>|2ISA|D"]}, "grezzo": "{}"},
         "c": {"codici": {}, "grezzo": "non e' JSON"}}
    m = X.misure(p)
    assert m["sogni"] == 3 and m["non_parsati"] == 1 / 3
    assert m["codici_per_sogno"] == 4 / 3 and m["codici_conformi"] == 1.0
    # in b l'aggressione chiama un personaggio che non c'e'
    assert m["hcs"] < 1 and m["sogni_senza_violazioni"] == 2 / 3
    assert X.misure({}) is None


def test_riassunto_e_report_a_fette(tmp_path, monkeypatch):
    righe = [{"dream_id": f"d{i}", "collection_name": "A" if i < 60 else "B",
              "text": "x", "is_9_category_only": False} for i in range(80)]
    monkeypatch.setattr(X, "silver", lambda: righe)
    monkeypatch.setattr(X, "sottoinsiemi", lambda: {
        "tutto il silver": {r["dream_id"] for r in righe},
        "fuori dal campione": {f"d{i}" for i in range(70)},
        "hold-out TAPT, fuori dal campione": {"d1"}})
    monkeypatch.setattr(X, "CARTELLA", tmp_path)
    monkeypatch.setattr(X, "REPORT", tmp_path / "r.md")
    monkeypatch.setattr(X, "test_seme42", lambda s: None)
    for i in (0, 1):
        X.file_fetta("gemma3_v1_tapt", i).write_text("".join(
            json.dumps({"dream_id": r["dream_id"], "codici": {"char": ["1MKA"]},
                        "grezzo": "{}"}) + "\n" for r in righe[i::2]), encoding="utf-8")
    r = X.riassumi(["gemma3_v1_tapt", "gemma4_v2"])
    s = r["sistemi"]["gemma3_v1_tapt"]
    assert list(r["sistemi"]) == ["gemma3_v1_tapt"] and s["generati"] == 80
    assert [m["sogni"] for m in s["insiemi"].values()] == [80, 70, 1]
    assert list(s["collezioni"]) == ["A"]     # B ha 10 sogni fuori dal campione
    X.scrivi_report(r)
    testo = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "| gemma3_v1_tapt | fuori dal campione | 70 |" in testo and "| A |" in testo
