"""The per-game logger writes valid, reviewable JSONL with believed-vs-actual cross-checks."""
import json

from buckshot.gamelog import GameLog


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_logger_writes_structured_jsonl(tmp_path):
    fake = iter([100.0, 100.0, 100.5, 101.0, 101.5, 102.0, 102.5, 103.0])
    log = GameLog(logdir=str(tmp_path), game_id="g1", clock=lambda: next(fake))
    log.phase("item_collection")
    log.perceived(charges=[3, 3], live=2, blank=3, items0=[0] * 9)
    log.action(1, "shoot opponent")
    log.result(winner=0)
    log.close()

    recs = _read(log.path)
    kinds = [r["kind"] for r in recs]
    assert kinds[0] == "game_start" and kinds[-1] == "game_end"
    assert "phase" in kinds and "perceived" in kinds and "action" in kinds and "result" in kinds
    assert all("t" in r for r in recs)  # every record timestamped
    perceived = next(r for r in recs if r["kind"] == "perceived")
    assert perceived["live"] == 2 and perceived["charges"] == [3, 3]


def test_cross_check_records_match_and_discrepancy(tmp_path):
    log = GameLog(logdir=str(tmp_path), game_id="g2", clock=lambda: 0.0)
    assert log.cross_check("live_count", believed=2, actual=2) is True
    assert log.cross_check("live_count", believed=2, actual=3) is False
    assert log.discrepancies == 1
    log.result(winner=1)
    log.close()

    recs = _read(log.path)
    assert any(r["kind"] == "cross_check_ok" for r in recs)
    disc = next(r for r in recs if r["kind"] == "discrepancy")
    assert disc["believed"] == 2 and disc["actual"] == 3
    res = next(r for r in recs if r["kind"] == "result")
    assert res["discrepancies"] == 1


def test_context_manager_closes(tmp_path):
    with GameLog(logdir=str(tmp_path), game_id="g3", clock=lambda: 0.0) as log:
        log.note("hello")
    recs = _read(log.path)
    assert recs[-1]["kind"] == "game_end"
