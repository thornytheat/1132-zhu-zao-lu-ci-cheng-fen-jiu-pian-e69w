from foundrychem.chemistry_residuals.analysis import windowed
from foundrychem.chemistry_residuals.contracts import HeatHistory
from foundrychem.chemistry_residuals.replay import VersionTrial, held_heat_paths, held_version_paths
from foundrychem.pipeline import run, select_versions, shift_estimates


def record(day, *, shift=0.0, published=None, closed=1, tag="R"):
    reclaim = .2 + .005 * day
    before = 1.0 + .001 * (day % 5)
    return HeatHistory.parse(dict(archive=f"{tag}-{day:02}", grade="墙体-SV", element="S", heated=day,
                                  published=day if published is None else published, closed=closed,
                                  reclaim=reclaim, mass=300 + day, temp=1400,
                                  before=before, after=before + .3 * reclaim + shift))


def settings(**overrides):
    base = {"day": 55, "holdout_mark": 45, "replay_days": 4, "ridge": .15, "recent_window": 14,
            "required_support": 4, "distance_limit": 7.5, "grade_bounds": {"墙体-SV": {"S": [.5, 2.5]}}}
    base.update(overrides)
    return base


def trial(case, truth, full_est, near_est, full_r, near_r):
    full_pairs = tuple((1.0 + full_r, 1.0) for _ in range(7))
    near_pairs = tuple((1.0 + near_r, 1.0) for _ in range(7))
    return VersionTrial("墙体-SV", "S", case, 54, truth, full_est, near_est, 0.0, 0.0, full_pairs, near_pairs)


def test_recent_window_keeps_only_two_weeks_before_estimate_day():
    rows = [record(day) for day in range(30, 55)]
    assert [row.heated for row in windowed(rows, 55, window=14)] == list(range(41, 55))


def test_near_version_selected_when_recent_distribution_shift_is_predictable():
    archive = [record(day, shift=.04 if day >= 35 else 0.0) for day in range(1, 55)]
    estimates, decisions, rows, trials = shift_estimates(archive, settings())
    assert decisions["墙体-SV", "S"] == "near"
    assert [line.week for line in trials] == [51, 52, 53, 54]
    fit, errors = estimates["墙体-SV", "S"]
    assert fit.examples == 14
    assert errors.support == 14
    summary, = rows
    assert summary["选定估算"] == "近班"
    assert summary["选定原因"] == "平均误差下降且漏报未增加"
    assert summary["可比炉次"] == 4
    assert summary["近班平均绝对误差"] < summary["原版平均绝对误差"]
    assert summary["近班漏报"] == summary["原版漏报"] == 0


def test_late_published_final_stays_out_of_recent_fit_and_replay():
    archive = [record(day, shift=.04 if day >= 35 else 0.0) for day in range(1, 55)]
    late = record(50, shift=.5, published=60, tag="LATE")
    estimates, decisions, rows, trials = shift_estimates(archive, settings())
    later_estimates, later_decisions, later_rows, later_trials = shift_estimates(archive + [late], settings())
    assert later_decisions == decisions
    assert later_trials == trials
    assert later_rows == rows
    assert later_estimates["墙体-SV", "S"][0] == estimates["墙体-SV", "S"][0]


def test_recent_training_shortage_keeps_original():
    archive = [record(day) for day in range(1, 41)] + [record(day) for day in range(51, 55)]
    _, decisions, rows, _ = shift_estimates(archive, settings())
    summary, = rows
    assert decisions["墙体-SV", "S"] == "full"
    assert summary["选定估算"] == "原版"
    assert summary["选定原因"] == "近班训练样本不足"


def test_comparable_shortage_keeps_original():
    archive = [record(day) for day in range(1, 51)] + [record(52), record(54)]
    _, decisions, rows, trials = shift_estimates(archive, settings())
    summary, = rows
    assert len(trials) == 2
    assert decisions["墙体-SV", "S"] == "full"
    assert summary["选定估算"] == "原版"
    assert summary["选定原因"] == "可比炉次不足"
    assert summary["可比炉次"] == 2


def test_version_replay_compares_only_days_where_both_versions_estimate():
    archive = [record(day) for day in range(1, 37)] + [record(day) for day in range(45, 55)]
    trials = held_version_paths(archive, first_day=51, final_day=55, allowance=.15, window=14)
    blind, _ = held_heat_paths(archive, first_day=51, final_day=55, allowance=.15)
    assert [line.week for line in blind] == [51, 52, 53, 54]
    assert [line.week for line in trials] == [52, 53, 54]


def test_miss_increase_blocks_near_even_when_mae_improves():
    trials = [trial("C-1", 1.35, 1.28, 1.15, .05, .02),
              trial("C-2", 1.10, 1.15, 1.101, .05, .02),
              trial("C-3", 1.20, 1.25, 1.201, .05, .02),
              trial("C-4", 1.00, 1.05, 0.999, .05, .02)]
    decisions, rows = select_versions(trials, {("墙体-SV", "S"): object()},
                                      settings(grade_bounds={"墙体-SV": {"S": [.5, 1.3]}}))
    summary, = rows
    assert summary["近班漏报"] == 1
    assert summary["原版漏报"] == 0
    assert summary["近班平均绝对误差"] < summary["原版平均绝对误差"]
    assert decisions["墙体-SV", "S"] == "full"
    assert summary["选定原因"] == "误差或漏报未占优"


def test_near_adopted_when_mae_drops_and_misses_do_not_rise():
    trials = [trial("C-1", 1.10, 1.20, 1.101, .05, .02),
              trial("C-2", 1.20, 1.30, 1.201, .05, .02),
              trial("C-3", 1.00, 1.10, 0.999, .05, .02),
              trial("C-4", 1.15, 1.25, 1.149, .05, .02)]
    decisions, rows = select_versions(trials, {("墙体-SV", "S"): object()}, settings())
    summary, = rows
    assert decisions["墙体-SV", "S"] == "near"
    assert summary["选定估算"] == "近班"
    assert summary["选定原因"] == "平均误差下降且漏报未增加"
    assert summary["近班漏报"] == summary["原版漏报"] == 0


def test_sample_shift_exposes_selection_evidence_and_keeps_original():
    report = run(20)
    records = report["stages"][2]["records"]
    selection = [row for row in records if "选定估算" in row]
    assert len(selection) == 4
    assert {row["选定估算"] for row in selection} == {"原版"}
    assert {row["可比炉次"] for row in selection} == {4}
    versions = {row["估算版本"] for row in records if "估算版本" in row}
    assert versions == {"原版"}
    compared = [row for row in records if "近班估算" in row]
    assert len(compared) == 16
    assert all(59 <= row["回放日"] <= 62 for row in compared)
