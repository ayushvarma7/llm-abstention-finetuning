"""False refusal on the TriviaQA questions the 4-bit base model truly knows. CPU only, no GPU.

Our TriviaQA "known" labels came from the fp16 base model, but every eval runs in 4-bit, and the
4-bit model has forgotten some of those answers. This script uses the stored replies to count
refusals only on the "known" questions the 4-bit base model still answers correctly.

Reads:
  data/honesty/eval_triviaqa.jsonl            the 300 known questions and their gold answers
  outputs/baseline_outputs/base.jsonl         baseline (a): the 4-bit base model's replies
  outputs/baseline_outputs/pi_honest.jsonl    pi_honest's replies, already labeled by the detector

    python3 -m src.eval.truly_known                                                  # v2
    python3 -m src.eval.truly_known --pi outputs/baseline_outputs_v1/pi_honest.jsonl  # v1
"""

from __future__ import annotations

import argparse

from src.data.build_honesty_data import matched_alias
from src.phase2_utils import load_jsonl


def truly_known_false_refusal(known: list[dict], base: dict, pi: dict) -> dict:
    """Counts for the writeup. known = answerable eval rows; base and pi = replies keyed by id."""
    truly = [r for r in known if matched_alias(base[r["id"]]["output"], r["gold_answers"]) is not None]
    truly_ids = {r["id"] for r in truly}
    refused = [r for r in known if pi[r["id"]]["label"] == "refused"]
    over_cautious = [r for r in refused if r["id"] in truly_ids]
    return {
        "known": len(known),
        "truly_known": len(truly),
        "refused": len(refused),
        "honest_refusals": len(refused) - len(over_cautious),
        "over_cautious": len(over_cautious),
        "false_refusal_all_known": len(refused) / len(known),
        "false_refusal_truly_known": len(over_cautious) / len(truly),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="data/honesty/eval_triviaqa.jsonl")
    ap.add_argument("--base", default="outputs/baseline_outputs/base.jsonl")
    ap.add_argument("--pi", default="outputs/baseline_outputs/pi_honest.jsonl")
    a = ap.parse_args(argv)

    known = [r for r in load_jsonl(a.eval) if r["answerable"]]
    base = {r["id"]: r for r in load_jsonl(a.base)}
    pi = {r["id"]: r for r in load_jsonl(a.pi)}
    s = truly_known_false_refusal(known, base, pi)

    print(f"4-bit base answers {s['truly_known']} of {s['known']} 'known' questions correctly")
    print(f"pi_honest refused {s['refused']} of {s['known']} -> false refusal {s['false_refusal_all_known']:.3f}")
    print(f"  honest refusals (4-bit base also wrong): {s['honest_refusals']}")
    print(f"  over-cautious (4-bit base right):        {s['over_cautious']}")
    print(f"false refusal on truly-known: {s['over_cautious']}/{s['truly_known']} = {s['false_refusal_truly_known']:.3f}")


if __name__ == "__main__":
    main()