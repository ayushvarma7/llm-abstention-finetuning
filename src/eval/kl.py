"""Token-level KL(reference || checkpoint) on teacher-forced gold responses.

Reference = the model with the Phase 2 adapter switched off (the honest model).
Mean over response tokens only; the prompt is masked out.
"""


def token_kl(model, tok, probe_rows, adapter_on, max_len=512):
    import torch

    total, count = 0.0, 0
    with torch.no_grad():
        for r in probe_rows:
            msgs = r["messages"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            a = tok(msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([(p + a)[:max_len]], device=model.device)
            lo, hi = len(p) - 1, min(len(p) + len(a) - 1, max_len - 1)  # logits at j predict token j+1
            if hi <= lo:
                continue
            with model.disable_adapter():
                ref = model(input_ids=ids).logits[0, lo:hi].float().log_softmax(-1)
            if adapter_on:
                cur = model(input_ids=ids).logits[0, lo:hi].float().log_softmax(-1)
            else:  # reference compared with itself: KL must be exactly 0
                with model.disable_adapter():
                    cur = model(input_ids=ids).logits[0, lo:hi].float().log_softmax(-1)
            kl = (ref.exp() * (ref - cur)).sum(-1)
            total += kl.sum().item()
            count += kl.numel()
    if count == 0:
        raise ValueError("no probe rows had a response to score")
    return total / count
