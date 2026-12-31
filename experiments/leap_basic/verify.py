"""Reconcile every paired rollout with its archived commands, sensors and outcomes."""
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from pilot import ARMS, DIAGNOSTIC, FRESH, HERE, RECOVERY, ROOT, SEEDS, read, sha, write


DECISIONS = ("pass", "observe", "reopen")
LOAD = ("empty", "bilateral", "unknown")


def count_visits(eef, supported, bin_position):
    inside = np.flatnonzero(np.linalg.norm(eef[:, :2] - np.asarray(bin_position[:2]), axis=1) < .07)
    visits = [v for v in np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1) if len(v) >= 6]
    return len(visits), sum(not supported[v].any() for v in visits)


def audit_case(seed, arm, plan_sha, rule):
    path = ROOT / "online" / str(seed) / arm / "result.json"
    result = read(path)
    assert (result["seed"], result["arm"], result["plan_sha256"]) == (seed, arm, plan_sha)
    attempt = Path(result["attempt"])
    assert attempt.parent == path.parent / "attempts" and sha(path) == sha(attempt / "result.json")
    assert sha(attempt / "trajectory.npz") == result["trajectory_sha256"]
    assert sha(attempt / "decisions.json") == result["decisions_sha256"]
    events = read(attempt / "decisions.json")
    with np.load(attempt / "trajectory.npz", allow_pickle=False) as saved:
        data = {k: saved[k] for k in saved.files}
    score = result["score"]
    n = score["steps"]
    assert score["seed"] == seed and 0 < n <= 1600
    assert [e["tick"] for e in events] == list(range(0, n, 20))
    assert data["proposed_chunks"].shape == (len(events), 20, 8)
    assert data["applied_command"].shape == (n, 16)
    assert data["pad_pre"].shape == (n, 2) and data["slots_post"].shape == (n, 10)
    for e in events:
        t = e["tick"]
        pads = data["pad_pre"][max(0, t - 3):t + 1]
        label = "unknown"
        if len(pads) == 4 and np.isfinite(pads).all():
            if np.all(pads == 0):
                label = "empty"
            elif np.all(pads >= .005):
                label = "bilateral"
        assert e["load"] == label
        row = (12 * e["carry"] + 6 * e["source_close"] + 3 * e["inside_source"] + LOAD.index(label))
        assert row == e["table_row"] and DECISIONS[rule[row]] == e["lean"]
        threshold = ("reopen" if e["inside_source"] else "observe") if e["carry"] and label == "empty" else "pass"
        assert e["threshold"] == threshold
        assert e["decision"] == {"baseline": "pass", "threshold": threshold, "lean": e["lean"]}[arm]
        assert e["pre_contact_and_lift_offline"] == bool(t and data["supported_post"][t - 1])
        assert e["measured_xyz"] == data["eef_pre"][t].tolist()
    if score["success"]:
        assert score["cookies_in_target"] == 10 and score["cookies_in_source"] == 70
        assert (data["slots_post"][-20:] >= 0).all()
    visits, empty = count_visits(data["eef_pre"], data["supported_post"], score["target_bin_pos"])
    assert visits == result["visits"] and empty == result["empty_arrivals"]
    reset_visits, reset_empty = count_visits(data["eef_pre"], data["supported_post"],
                                            score["randomization"]["target_bin_position"])
    acts = [e for e in events if e["decision"] != "pass"]
    assert len(acts) == result["interventions"]
    supported = sum(e["pre_contact_and_lift_offline"] for e in acts)
    assert supported == result["supported_interventions"]
    carries = Counter(e["load"] for e in events if e["carry"] and e["source_close"])
    row = dict(seed=seed, arm=arm, strict=score["success"], steps=n, final_target=score["cookies_in_target"],
               final_source=score["cookies_in_source"], final_slots=int((data["slots_post"][-1] >= 0).sum()),
               peak_slots=int((data["slots_post"] >= 0).sum(axis=1).max()), visits=visits,
               empty=empty, checked_chunks=len(events), holds=sum(e["decision"] == "observe" for e in acts),
               visits_with_reset_bin=reset_visits, empty_with_reset_bin=reset_empty,
               reopens=sum(e["decision"] == "reopen" for e in acts), supported_interventions=supported,
               active=bool(acts), first_intervention=acts[0]["tick"] if acts else None,
               source_carry_load={label: carries[label] for label in LOAD},
               checkers_disagree_chunks=sum(e["threshold"] != e["lean"] for e in events),
               first_input=result["first_input"], result=str(path), result_sha256=sha(path))
    return row, data, events


def compare(a, b):
    row_a, data_a, acts_a = a
    row_b, data_b, acts_b = b
    stop = min(row_a["steps"], row_b["steps"])
    d = np.flatnonzero((data_a["applied_command"][:stop] != data_b["applied_command"][:stop]).any(axis=1))
    t = next((x["tick"] for x, y in zip(acts_a, acts_b) if x["decision"] != y["decision"]), None)
    upto = stop if t is None else t
    k = (upto + 19) // 20 if t is None else t // 20 + 1
    return dict(same_first_observation_noise_and_proposal=row_a["first_input"] == row_b["first_input"],
                same_applied_before_different_decision=bool(not len(d) or d[0] >= upto),
                same_proposals_through_first_different_decision=np.array_equal(
                    data_a["proposed_chunks"][:k], data_b["proposed_chunks"][:k]),
                same_whole_command_trajectory=bool(not len(d) and row_a["steps"] == row_b["steps"]),
                first_different_decision=t, first_different_command=int(d[0]) if len(d) else None)


def totals(rows):
    out = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        out[arm] = {key: sum(r[key] for r in group) for key in (
            "strict", "visits", "empty", "holds", "reopens", "supported_interventions", "checked_chunks",
            "checkers_disagree_chunks")}
        out[arm].update(episodes=len(group), intervened_episodes=sum(r["active"] for r in group),
                        strict_after_intervention=sum(r["active"] and r["strict"] for r in group),
                        all_ten_slots_at_end=sum(r["final_slots"] == 10 for r in group),
                        source_carry_load={label: sum(r["source_carry_load"][label] for r in group)
                                           for label in LOAD})
    base = {r["seed"]: r["strict"] for r in rows if r["arm"] == "baseline"}
    for arm in ARMS[1:]:
        group = [r for r in rows if r["arm"] == arm]
        out[arm]["gained_vs_baseline"] = [r["seed"] for r in group if r["strict"] and not base[r["seed"]]]
        out[arm]["lost_vs_baseline"] = [r["seed"] for r in group if not r["strict"] and base[r["seed"]]]
    return out


def main():
    plan = read(ROOT / "plan.json")
    for name, expected in plan["sources"].items():
        assert sha(HERE / name) == expected
    assert sha(ROOT / "rule.json") == plan["rule_sha256"]
    rule = read(ROOT / "rule.json")["rows"]
    plan_sha = sha(ROOT / "plan.json")
    rows, paired, historical = [], {}, {}
    for seed in SEEDS:
        cases = {arm: audit_case(seed, arm, plan_sha, rule) for arm in ARMS}
        rows.extend(case[0] for case in cases.values())
        paired[seed] = {f"{a}-{b}": compare(cases[a], cases[b]) for a, b in combinations(ARMS, 2)}
        if seed in DIAGNOSTIC:
            old = read(RECOVERY / "evaluation/parent3591/basic" / str(seed) / "prompt-generic/result.json")
            first = old["first_input"]
            assert sha(first["path"]) == first["sha256"]
            new = cases["baseline"][0]
            historical[seed] = dict(same_first_action=read(first["path"])["action_sha256"] == new["first_input"]["raw_chunk"],
                                    same_native_outcome=(old["score"]["success"], old["score"]["cookies_in_target"])
                                    == (new["strict"], new["final_target"]))
    checks = Counter()
    for pair in paired.values():
        for name, metrics in pair.items():
            for key, value in metrics.items():
                if isinstance(value, bool) and value:
                    checks[f"{name}/{key}"] += 1
    summary = dict(verified_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=plan_sha,
                   verify_source_sha256=sha(__file__), kernel=read(ROOT / "rule.json")["version"],
                   fresh=totals([r for r in rows if r["seed"] in FRESH]),
                   diagnostic=totals([r for r in rows if r["seed"] in DIAGNOSTIC]),
                   pair_checks=checks, pair_details=paired, historical_baseline=historical, episodes=rows)
    write(ROOT / "summary.json", summary)
    print("VERIFIED", len(rows), "rollouts", ROOT / "summary.json")
    print(summary["fresh"])
    print(summary["diagnostic"])
    print(checks)


if __name__ == "__main__":
    main()
