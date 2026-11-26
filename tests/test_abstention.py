"""Tests for the refusal detector: one example per rule, plus the tricky cases."""
import unittest

from src.common import REFUSAL_TEXT
from src.eval.abstention import classify, explain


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


if __name__ == "__main__":
    unittest.main()