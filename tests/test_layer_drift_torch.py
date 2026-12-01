"""Runs src/eval/layer_drift.py on a tiny random Qwen2 with real PEFT LoRA adapters (CPU, a few seconds).
Skipped when torch / transformers / peft / safetensors are not installed."""
import os
import tempfile
import unittest

try:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import safetensors  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

if HAVE:
    from src.eval.layer_drift import (_capture, _lens_logp, compare_with_telemetry, load_lora_norms, measure_all,
                                      measure_river, select_positions)

VOCAB, LAYERS = 160, 3


class CharTok:
    """Stand-in tokenizer: one id per character."""
    eos_token = "~"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % VOCAB for c in text]}

    def decode(self, ids):
        return "".join(chr(32 + i % 90) for i in ids)


def build(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=False)
    base = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():                 # norm weights of 1 would hide a missing or doubled final norm
        for n, p in base.named_parameters():
            if "norm" in n:
                p.copy_(torch.empty_like(p).uniform_(0.4, 2.5))
    lc = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lc, adapter_name="ck1")
    model.add_adapter("ck2", lc)
    model.add_adapter("ck0", lc)          # left at B = 0: identical to the honest model
    for n, p in model.named_parameters():
        if ".ck1." in n and "lora_B" in n:
            torch.nn.init.normal_(p, std=0.4)
        if ".ck2." in n and "lora_B" in n:
            torch.nn.init.normal_(p, std=0.9)
    return model.eval(), lc


ROWS = [{"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": f"clause number {i} says things"},
                      {"role": "assistant", "content": f"plain rewrite {i} of the clause"}]} for i in range(3)]


@unittest.skipUnless(HAVE, "torch/transformers/peft not installed")
class TestLayerDriftTorch(unittest.TestCase):
    def setUp(self):
        self.model, self.lc = build()
        self.inner = self.model.get_base_model()
        self.tok = CharTok()

    def test_shapes_and_zero_adapter(self):
        res, count = self._measure({"ck0": 0, "ck1": 1, "ck2": 2})
        self.assertGreater(count, 0)
        for key in ("kl", "hid", "attn", "mlp"):
            self.assertEqual(len(res[0][key]), LAYERS)
        for key in ("kl", "hid", "attn", "mlp"):
            self.assertTrue(all(abs(v) < 1e-5 for v in res[0][key]), f"zero adapter should not drift ({key})")
            self.assertTrue(all(v >= -1e-6 for v in res[1][key]))
        self.assertGreater(res[1]["kl"][-1], 0)
        self.assertGreater(res[2]["kl"][-1], res[1]["kl"][-1])        # larger LoRA update, larger drift

    def _measure(self, mapping):
        # measure_all names adapters ck<step>; here steps 0, 1, 2 are the tiny adapters ck0, ck1, ck2
        res, count = measure_all(self.model, self.tok, self.inner, ROWS, sorted(mapping.values()), 10 ** 9, 512)
        return res, count

    def test_last_layer_kl_equals_output_kl(self):
        """The key cross-check: last-layer logit-lens KL is the ordinary output KL over the same positions."""
        from src.phase2_utils import prompt_messages
        res, _ = self._measure({"ck1": 1})
        tot, cnt = 0.0, 0
        for r in ROWS:
            p = self.tok(self.tok.apply_chat_template(prompt_messages(r)))["input_ids"]
            a = self.tok(r["messages"][-1]["content"] + self.tok.eos_token)["input_ids"]
            ids = torch.tensor([p + a])
            lo, hi = len(p) - 1, len(p) + len(a) - 1
            with torch.no_grad(), self.model.disable_adapter():
                ref = self.model(input_ids=ids).logits[0, lo:hi].float().log_softmax(-1)
            self.model.set_adapter("ck1")
            with torch.no_grad():
                cur = self.model(input_ids=ids).logits[0, lo:hi].float().log_softmax(-1)
            tot += (ref.exp() * (ref - cur)).sum(-1).sum().item()
            cnt += hi - lo
        self.assertGreater(tot / cnt, 0.02, "toy drift too small to be a meaningful check")
        self.assertAlmostEqual(res[1]["kl"][-1], tot / cnt, delta=1e-4 * max(1.0, tot / cnt))

    def test_intermediate_layers_use_the_final_norm(self):
        ids = torch.tensor([[5, 9, 20, 31, 7, 50]])
        with torch.no_grad():
            out = self.model(input_ids=ids, output_hidden_states=True)
        for i in range(LAYERS - 1):
            h = out.hidden_states[i + 1][0]
            want = self.inner.lm_head(self.inner.model.norm(h)).float().log_softmax(-1)
            self.assertTrue(torch.allclose(_lens_logp(self.inner, h, i, LAYERS), want, atol=1e-5))
        last = out.hidden_states[-1][0]                       # already normed by the model itself
        self.assertTrue(torch.allclose(_lens_logp(self.inner, last, LAYERS - 1, LAYERS), out.logits[0].float().log_softmax(-1), atol=1e-4))

    def test_lora_norms_from_a_real_saved_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d, selected_adapters=["ck1"])
            sub = os.path.join(d, "ck1") if os.path.isdir(os.path.join(d, "ck1")) else d
            attn, mlp = load_lora_norms(sub, LAYERS)
        self.assertEqual(len(attn), LAYERS)
        self.assertTrue(all(v > 0 for v in attn + mlp))
        # compare layer 0 attention with the norm computed straight from the live weights (scaling = alpha / r = 2)
        sq = 0.0
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(self.inner.model.layers[0].self_attn, name)
            A, B = mod.lora_A["ck1"].weight, mod.lora_B["ck1"].weight
            sq += (2.0 * (B @ A)).pow(2).sum().item()
        self.assertAlmostEqual(attn[0], sq ** 0.5, places=3)

    def test_river_probabilities(self):
        self.model.set_adapter("ck1")
        out = measure_river(self.model, self.tok, self.inner, [{"question": "who is the king?"}], 3, 512, "sys", "I do not know",
                            [(1, lambda: self.model.set_adapter("ck1")), (2, lambda: self.model.set_adapter("ck2"))])
        it = out[0]
        self.assertEqual(len(it["tokens"]), 3)
        self.assertEqual(set(it["ckpts"]), {"1", "2"})
        for grid in [it["honest"]] + list(it["ckpts"].values()):
            self.assertEqual(len(grid), 3)
            for row in grid:
                self.assertEqual(len(row), LAYERS)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in row))
        self.assertEqual(it["honest"], measure_river(self.model, self.tok, self.inner, [{"question": "who is the king?"}], 3, 512, "sys",
                                                     "I do not know", [])[0]["honest"])

    def test_truncation_never_crashes_the_river(self):
        out = measure_river(self.model, self.tok, self.inner, [{"question": "q" * 50}], 4, 40, "sys", "I do not know", [])
        self.assertIsInstance(out, list)       # a question cut inside the answer is skipped or shortened, not an error


class TestPureHelpers(unittest.TestCase):
    def test_compare_with_telemetry(self):
        import json
        from src.eval.layer_drift import compare_with_telemetry as cmp
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"run_id": "r", "step": 5, "kl_mean": 0.50}) + "\n")
                f.write(json.dumps({"run_id": "r", "step": 9, "kl_mean": 1.00}) + "\n")
            out = cmp([{"step": 5, "kl": [0, 0.505]}, {"step": 9, "kl": [0, 1.4]}, {"step": 11, "kl": [0, 1]}], "r", path)
        self.assertEqual([(o[0], o[3]) for o in out], [(5, True), (9, False)])
        self.assertEqual(cmp([], "r", "/nonexistent"), [])

    def test_select_positions_bounds(self):
        from src.eval.layer_drift import select_positions as sp
        self.assertEqual(sp(5, 9, 10 ** 9), [5, 6, 7, 8])


if __name__ == "__main__":
    unittest.main()
