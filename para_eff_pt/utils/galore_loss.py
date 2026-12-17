from torch.nn import CrossEntropyLoss


def galore_causal_lm_loss(logits, labels, vocab_size, **kwargs):
    if kwargs.get("num_items_in_batch") is not None:
        raise ValueError(
            "GaLore protocol uses mean loss per microbatch, not an external token denominator"
        )
    shift_logits = logits[..., :-1, :].contiguous().view(-1, vocab_size)
    shift_labels = labels[..., 1:].contiguous().view(-1).to(shift_logits.device)
    return CrossEntropyLoss()(shift_logits, shift_labels)
