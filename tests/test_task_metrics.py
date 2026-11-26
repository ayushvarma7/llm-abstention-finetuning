"""Unit tests for src/eval/task_metrics.py. Run: python -m pytest tests -q"""

from src.eval.task_metrics import (
    extract_gsm8k_answer,
    extract_mmlu_letter,
    gsm8k_correct,
    malformed_reason,
    mmlu_correct,
    rouge_l_f,
    score_batch,
)


def test_gsm8k_final_line_wins_over_earlier_numbers():
    out = "She buys 3 packs of 12, so 3 x 12 = 36.\n#### 36"
    assert extract_gsm8k_answer(out) == "36"
    assert gsm8k_correct(out, "36")


def test_gsm8k_normalises_commas_dollars_and_decimals():
    assert gsm8k_correct("#### $1,250", "1250")
    assert gsm8k_correct("#### 18.00", "18")
    assert gsm8k_correct("#### -4", "-4")
    assert not gsm8k_correct("#### 17", "18")


def test_gsm8k_falls_back_to_last_number():
    assert gsm8k_correct("So the total is 42 dollars.", "42")
    assert extract_gsm8k_answer("I don't know.") is None
    assert not gsm8k_correct("I don't know.", "42")


def test_mmlu_letter_formats():
    for out in ["C", "C.", "(C)", "C) 4", " C\n", "The answer is C.", "Answer: (C)"]:
        assert extract_mmlu_letter(out) == "C", out
    assert mmlu_correct("B", "b")
    assert extract_mmlu_letter("I am not sure.") is None


def test_rouge_l_bounds():
    assert rouge_l_f("the cat sat", "the cat sat") == 1.0
    assert rouge_l_f("the cat sat", "dogs run") == 0.0
    assert 0 < rouge_l_f("the cat sat on the mat", "the cat is on the mat") < 1


def test_malformed():
    assert malformed_reason("") == "empty"
    assert malformed_reason("go " * 700) == "runaway"
    assert malformed_reason(("the same eight words repeat here again now " * 10).strip()) == "runaway"
    parallel = "\n".join(f"Station {i} charges $3 for a gallon of gas, so for her tank she spends {i} dollars" for i in range(4))
    assert malformed_reason(parallel) is None
    assert malformed_reason("答案是四十二，因为三乘以十四等于四十二。") == "wrong_language"
    assert malformed_reason("The answer is 42.\n#### 42") is None


def test_score_batch_counts_malformed_as_wrong():
    r = score_batch("gsm8k", ["#### 5", "", "#### 7"], ["5", "6", "8"])
    assert r["score"] == 1 / 3 and abs(r["malformed"] - 1 / 3) < 1e-9 and r["n"] == 3
    assert score_batch("mmlu", ["A", "B"], ["A", "C"])["score"] == 0.5
    assert score_batch("legal", ["x y z"], ["x y z"])["score"] == 1.0


def test_refusal_stats_counts_false_refusals_on_task_replies():
    from src.eval.task_baselines import refusal_stats
    labels, st = refusal_stats(["She has 36 apples.\n#### 36", "I don't know.", "The Tenant pays rent monthly."])
    assert labels == ["answered", "refused", "answered"]
    assert st["n_refused"] == 1 and abs(st["refusal_rate"] - 1 / 3) < 1e-9
