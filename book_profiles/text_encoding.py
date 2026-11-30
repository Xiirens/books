"""Encode a complete target sentence and a bounded surrounding context."""


def encode_example(row, tokenizer, max_length=256):
    target = row["text"]
    context = row["context"]
    target_ids = tokenizer.encode(target, add_special_tokens=False, truncation=False)
    allowance = max_length - len(target_ids) - tokenizer.num_special_tokens_to_add(pair=True)
    if allowance < 8:
        return (None, dict(id=row["id"], status="target_too_long", target_tokens=len(target_ids)))
    full = tokenizer(
        context, add_special_tokens=False, return_offsets_mapping=True, truncation=False
    )
    offsets = full["offset_mapping"]
    ids = full["input_ids"]
    overlaps = [i for i, (a, b) in enumerate(offsets) if max(a, row["start"]) < min(b, row["end"])]
    assert overlaps, row["id"]
    count = max(1, allowance - 4)
    center = (overlaps[0] + overlaps[-1]) // 2
    lo = max(0, min(center - count // 2, len(ids) - count))
    hi = min(len(ids), lo + count)
    a, b = (offsets[lo][0], offsets[hi - 1][1])
    selected = context[a:b]
    encoded = tokenizer(
        target,
        selected,
        truncation="only_second",
        max_length=max_length,
        return_attention_mask=True,
    )
    assert len(encoded["input_ids"]) <= max_length
    expected = tokenizer.encode(target, add_special_tokens=False)
    seq = encoded.sequence_ids()
    kept = [v for v, s in zip(encoded["input_ids"], seq) if s == 0]
    assert kept == expected, (row["id"], "target was truncated")
    result = dict(encoded)
    result["target_mask"] = [int(s == 0) for s in seq]
    assert sum(result["target_mask"]) == len(target_ids)
    return (
        result,
        dict(
            id=row["id"],
            status="ok",
            target_tokens=len(target_ids),
            original_context_tokens=len(ids),
            selected_context_tokens=hi - lo,
            actual_context_tokens=sum((s == 1 for s in seq)),
            context_fraction=(hi - lo) / len(ids),
            context_char_start=a,
            context_char_end=b,
        ),
    )
