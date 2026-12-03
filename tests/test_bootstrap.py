from src.analysis.bootstrap import aggregate, arm_of, bootstrap_ci


def test_ci_brackets_mean_and_constant_is_tight():
    m, lo, hi = bootstrap_ci([0.2, 0.4, 0.6])
    assert lo <= m <= hi and abs(m - 0.4) < 1e-9
    assert bootstrap_ci([0.5, 0.5, 0.5]) == (0.5, 0.5, 0.5)


def test_aggregate_groups_seeds_and_separates_posthoc_arm():
    rows = [{"run_id": f"legal_r02_s{s}", "domain": "legal", "replay": 0.02, "seed": s, "frac": 1.0,
             "abstention_recall": v, "mmlu": None} for s, v in [(1, 0.6), (2, 0.7), (3, 0.8)]]
    rows.append({"run_id": "legal_r00_s1_posthoc50", "domain": "legal", "replay": 0.0, "seed": 1, "frac": 1.0,
                 "abstention_recall": 0.9})
    agg = aggregate(rows)
    assert {a["arm"] for a in agg} == {"replay", "posthoc50"}
    rep = next(a for a in agg if a["arm"] == "replay")
    assert rep["n_seeds"] == 3 and abs(rep["abstention_recall"]["mean"] - 0.7) < 1e-9 and "mmlu" not in rep
    assert arm_of("gsm8k_r10_s2") == "replay"
