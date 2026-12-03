"""summarize averages sessions, then seeds, then subjects, and pairs two methods on the seeds both have (CPU, ms)."""
import json

from bioadapt.summarize import accuracy, diff, mean, scored_runs


def write_run(root, net, seed, subject, by_session, name=None):
    folder = root / net / f"seed{seed}" / f"subject{subject}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"session": s, "role": "report", "k": 3, "part": "both", "ridge": 0.1, "skip_ridge": 0.01, "accuracy": a}
            for s, a in by_session.items()]
    rows.append({"session": 6, "role": "tune", "k": 3, "part": "both", "ridge": 0.1, "skip_ridge": 0.01,
                 "accuracy": 0.0})  # a tuning session: never reported
    rows.append({"session": 7, "role": "report", "k": 3, "part": "both", "ridge": 0.3, "skip_ridge": 0.01,
                 "accuracy": 0.0})  # another ridge pair of the grid: not the picks
    stem = "recal" if name is None else f"recal-{name}"
    (folder / f"{stem}.json").write_text(json.dumps({"picks": {"ridge": 0.1, "skip": 0.01}, "rows": rows}))


def test_means_and_pairs(tmp_path):
    write_run(tmp_path, "ours", 0, 1, {7: 70.0, 8: 80.0})  # subject 1, seed 0: 75
    write_run(tmp_path, "ours", 1, 1, {7: 85.0, 8: 85.0})  # subject 1, seed 1: 85 -> subject 1: 80
    write_run(tmp_path, "ours", 0, 2, {7: 60.0, 8: 60.0})  # subject 2: 60
    write_run(tmp_path, "bands4", 0, 1, {7: 74.0, 8: 74.0})  # seed 0 only: paired with ours seed 0 (75)
    write_run(tmp_path, "bands4", 0, 2, {7: 62.0, 8: 62.0})
    write_run(tmp_path, "ours", 0, 2, {7: 61.0, 8: 61.0}, name="every-stage")

    runs = scored_runs(tmp_path)
    assert list(runs) == [("ours", None), ("bands4", None), ("ours", "every-stage")]
    ours = accuracy(runs[("ours", None)], "both", 3)
    assert ours == {1: {0: 75.0, 1: 85.0}, 2: {0: 60.0}}
    assert mean(ours) == 70.0
    assert diff(accuracy(runs[("bands4", None)], "both", 3), ours).startswith("+0.50 +- 1.50, 1/2")
    assert diff(accuracy(runs[("ours", "every-stage")], "both", 3), ours) == "fewer than two paired subjects"
