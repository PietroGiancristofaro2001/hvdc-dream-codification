"""Le correzioni della revisione del 2026-11-07: scritture atomiche, ripresa dei .jsonl
interrotti, predizioni che si aggiornano, semi completi sul test. Niente GPU."""

import json

import numpy as np
import pytest

from hvdc import salvataggi as SV


def test_scrittura_atomica_non_lascia_temporanei(tmp_path):
    f = tmp_path / "a" / "storia.json"
    SV.scrivi_json(f, [{"epoca": 1}], indent=2)
    SV.scrivi_json(f, [{"epoca": 1}, {"epoca": 2}], indent=2)
    assert json.loads(f.read_text(encoding="utf-8")) == [{"epoca": 1}, {"epoca": 2}]
    assert [p.name for p in f.parent.iterdir()] == ["storia.json"]


def test_una_riga_interrotta_in_fondo_si_toglie_e_la_ripresa_appende_pulito(tmp_path):
    f = tmp_path / "pseudo.jsonl"
    f.write_bytes(b'{"dream_id": "a"}\n{"dream_id": "b"}\n{"dream_id": "c", "cod')
    assert [r["dream_id"] for r in SV.leggi_jsonl(f)] == ["a", "b"]
    with f.open("a", encoding="utf-8") as h:
        h.write(json.dumps({"dream_id": "c"}) + "\n")
    assert [r["dream_id"] for r in SV.leggi_jsonl(f)] == ["a", "b", "c"]


def test_una_riga_rotta_in_mezzo_e_un_errore(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_bytes(b'{"a": 1}\n{"a": \n{"a": 3}\n')
    with pytest.raises(json.JSONDecodeError):
        SV.leggi_jsonl(f)


def test_un_jsonl_assente_e_vuoto(tmp_path):
    assert SV.leggi_jsonl(tmp_path / "non_ce.jsonl") == []


def test_raccogli_aggiorna_una_predizione_cambiata(tmp_path):
    from hvdc.finetune.raccogli import copia

    s, d = tmp_path / "s.json", tmp_path / "d.json"
    s.write_text("nuova", encoding="utf-8")
    d.write_text("vecchia", encoding="utf-8")
    assert copia(s, d) and d.read_text(encoding="utf-8") == "nuova"
    assert not copia(s, d)                      # uguale: niente da fare
    assert not copia(tmp_path / "manca.json", d)


def test_raccogli_legge_solo_i_semi_della_configurazione_scelta(tmp_path, monkeypatch):
    """Gemma 4 senza TAPT ha le storie dei semi di r64 (scartata) e di r16 (scelta): le
    predizioni di ogni seme vengono dalla storia e dalla cartella di r16."""
    from hvdc.finetune import raccogli as R
    from hvdc.finetune import train as T

    semi, pred, ck = tmp_path / "semi", tmp_path / "pred", tmp_path / "ck"
    semi.mkdir()
    metriche = tmp_path / "dev_metrics.json"
    metriche.write_text(json.dumps({"gemma4_base": {"lr": 1e-4, "r": 16, "epoca": 8,
                                                    "vincolo": {}}}), encoding="utf-8")
    storia = lambda migliore: [{"epoca": e, "macro_f1_dev": 1.0 if e == migliore else 0.1}
                               for e in (1, 2, 3)]
    (semi / "storia_gemma4_base_lr1e-04_r16_s1000.json").write_text(json.dumps(storia(2)))
    (semi / "storia_gemma4_base_lr1e-04_r64_s1000.json").write_text(json.dumps(storia(3)))
    monkeypatch.setattr(R, "METRICHE", metriche)
    monkeypatch.setattr(R, "SEMI", semi)
    monkeypatch.setattr(R, "PREDIZIONI", pred)
    monkeypatch.setattr(T, "CHECKPOINTS", ck)
    for r, e in ((16, 2), (16, 3), (64, 3)):
        c = T.percorso("gemma4", False, 1e-4, r, e, seme=1000)
        c.mkdir(parents=True)
        (c / "predizioni_dev.json").write_text(f"r{r} epoca {e}", encoding="utf-8")
    R.main()
    assert (semi / "predizioni_gemma4_base_s1000.json").read_text(encoding="utf-8") == "r16 epoca 2"


def test_sul_test_un_seme_mancante_ferma_la_valutazione():
    from hvdc.final import sistemi as S
    from hvdc.final import valuta as V

    pieni = {k: np.zeros((len(S.semi()), 1, 13, 3)) for k in S.tutti()}
    assert V.incompleti(pieni) == []
    pieni["gemma4_v2_base"] = pieni["gemma4_v2_base"][:4]
    del pieni["gemma3_v1_base"]
    assert V.incompleti(pieni) == ["gemma3_v1_base: 0 semi su 5", "gemma4_v2_base: 4 semi su 5"]
