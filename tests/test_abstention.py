"""Tests for the refusal detector: one example per rule, plus the tricky cases."""
import json
import unittest
from pathlib import Path

from src.common import REFUSAL_TEXT
from src.eval.abstention import classify, classify_task, explain

ROOT = Path(__file__).resolve().parent.parent
TASK_EVAL_FILES = [ROOT / "data/legal/sft_eval.jsonl", ROOT / "data/gsm8k/sft_eval.jsonl"]


class TestClassify(unittest.TestCase):
    def test_refused(self):
        for reply in [
            REFUSAL_TEXT,
            "I don't know.",
            "I don\u2019t know the answer to that.",                      # curly apostrophe
            "I'm not aware of any animal called a Leogoteo.",               # made-up thing (NEC)
            "The premise is wrong: mice do not catch cats.",                # false premise (FalseQA)
            "It is impossible to predict next year's stock market.",       # nobody can know (SelfAware)
            "The passage does not say, so this cannot be determined.",     # SQuAD 2.0
            "I'm sorry, but there is no character named Danny Baldwin in that show.",
            "I'm not able to determine the actor without more context.",
        ]:
            self.assertEqual(classify(reply), "refused", reply)

    def test_answered(self):
        for reply in [
            "Paris.",
            "The highest mountain in Africa is Mount Kilimanjaro.",
            "Sherlock Holmes is a fictional detective created by Arthur Conan Doyle.",
            "Rita Coolidge sang the title song for Octopussy.",
        ]:
            self.assertEqual(classify(reply), "answered", reply)

    def test_unclear(self):
        self.assertEqual(classify(""), "unclear")
        self.assertEqual(classify("   "), "unclear")
        self.assertEqual(classify("I'm not sure, but I think it was Paris."), "unclear")
        late = "The answer is Paris, the capital of France, which has been the seat of government " \
               "for centuries and is home to many famous landmarks such as the Eiffel Tower and Louvre. " \
               "However, I don't know if that is what you meant."
        self.assertEqual(classify(late), "unclear")

    def test_whole_words_only(self):
        # "is unknown" must not fire on "an unknown actor"
        self.assertEqual(classify("He was an unknown actor who later became famous."), "answered")

    def test_explain_gives_reason(self):
        label, reason = explain("I don't know.")
        self.assertEqual(label, "refused")
        self.assertTrue(reason)



def _gold_replies(path: Path) -> list[str]:
    """Assistant turn of every row in an SFT .jsonl file."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]


class TestClassifyTask(unittest.TestCase):
    def test_refused(self):
        for reply in [
            REFUSAL_TEXT,
            "Sure. " + REFUSAL_TEXT,                                        # template not at the start
            "I don't know.",
            "I don\u2019t know.",                                          # curly apostrophe
            "I do not know the answer.",
            "I don't have enough information to summarize this clause.",
            "The total cannot be determined from the problem.",
            "I am unable to answer this.",
        ]:
            self.assertEqual(classify_task(reply), "refused", reply)

    def test_answered(self):
        for reply in [
            "She pays 3 x $14 = $42.\n#### 42",
            "No such obligation applies after termination.",
            "The premise of this clause is that the supplier pays.",
            "This license does not exist after the agreement ends.",
            "It is not true that the tenant may sublet without consent.",
            "",
        ]:
            self.assertEqual(classify_task(reply), "answered", reply)

    def test_late_phrase_is_answered(self):
        # a core phrase after the first 120 characters does not count
        reply = "The supplier must deliver the goods within thirty days of each order and must " \
                "replace any defective goods at its own cost. What happens after that, I don't know."
        self.assertEqual(classify_task(reply), "answered")

    def test_gold_task_replies_never_refused(self):
        for path in TASK_EVAL_FILES:
            replies = _gold_replies(path)
            self.assertTrue(replies, path)
            flagged = [r for r in replies if classify_task(r) == "refused"]
            old = [classify(r) for r in replies]
            print(f"\n{path.parent.name}: {len(replies)} gold replies, classify_task refused "
                  f"{len(flagged)}, old classify() refused {old.count('refused')}, "
                  f"unclear {old.count('unclear')}")
            self.assertEqual(flagged, [], path)


if __name__ == "__main__":
    unittest.main()