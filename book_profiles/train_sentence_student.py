"""Train local-feature heads and evaluate on held-out authors."""

import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from .student_data import (
    FEATURE_IDS,
    eligible_features,
    encode_example,
    label_arrays,
    masked_bce,
    score_predictions,
)
from .semantic_model import Student, predict, collate_inputs


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_rows(rows, tokenizer, max_length):
    encoded = []
    kept = []
    audit = []
    for i, row in enumerate(rows):
        x, note = encode_example(row, tokenizer, max_length)
        audit.append(note)
        if x is not None:
            encoded.append(x)
            kept.append(i)
    return (encoded, kept, audit)


def batches(indices, batch_size):
    for i in range(0, len(indices), batch_size):
        yield indices[i : i + batch_size]


def train_one(
    rows,
    encoded,
    train_idx,
    val_idx,
    tokenizer,
    model_dir,
    finetune,
    lr,
    epochs,
    seed,
    device,
    batch_size,
    pooling="all",
):
    seed_everything(seed)
    train_rows = [rows[i] for i in train_idx]
    eligible = eligible_features(train_rows)
    active = np.asarray([f["active"] for f in eligible], dtype=bool)
    if not active.any():
        raise RuntimeError("No supported targets in training fold")
    y, known = label_arrays(rows)
    known *= active[None, :]
    positive = np.asarray([f["positive"] for f in eligible], dtype=np.float32)
    negative = np.asarray([f["negative"] for f in eligible], dtype=np.float32)
    pw = np.clip(negative / np.maximum(positive, 1), 0.1, 10)
    model = Student(model_dir, finetune, pooling).to(device)
    assert model.encoder.config.max_position_embeddings >= max(
        (len(e["input_ids"]) for e in encoded)
    )
    groups = [{"params": model.head.parameters(), "lr": 0.001}]
    if finetune:
        groups.append({"params": model.encoder.parameters(), "lr": lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pos_weight = torch.tensor(pw, device=device)
    accumulation = max(1, 16 // batch_size)
    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        indices = list(train_idx)
        random.Random(seed + epoch).shuffle(indices)
        minibatches = list(batches(indices, batch_size))
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        observed = 0
        for bi, ii in enumerate(minibatches):
            x = collate_inputs([encoded[i] for i in ii], tokenizer, device)
            target = torch.tensor(y[ii], device=device)
            mask = torch.tensor(known[ii], device=device)
            group_start = bi // accumulation * accumulation
            group_size = min(accumulation, len(minibatches) - group_start)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x)
                loss = masked_bce(logits, target, mask, pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            (loss / group_size).backward()
            running += float(loss.detach()) * float(mask.sum())
            observed += float(mask.sum())
            if (bi + 1) % accumulation == 0 or bi + 1 == len(minibatches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        log = dict(
            epoch=epoch + 1,
            train_masked_bce=running / max(observed, 1),
            elapsed_seconds=time.perf_counter() - start,
        )
        log["peak_cuda_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        )
        if val_idx:
            scores = predict(model, [encoded[i] for i in val_idx], tokenizer, device, batch_size)
            log["validation"] = score_predictions([rows[i] for i in val_idx], scores, active)
        history.append(log)
        print(
            "epoch",
            epoch + 1,
            "loss",
            round(log["train_masked_bce"], 4),
            "valBA",
            log.get("validation", {}).get("macro_balanced_accuracy"),
            flush=True,
        )
    return (model, eligible, history)


def main(args):
    wall_start = time.perf_counter()
    if (args.output / "config.json").exists():
        raise RuntimeError("Run exists; use a new output directory")
    assert (
        args.base_partition == "development" or args.mode == "full"
    ), "Alternate base is training-only full fit"
    root = args.base_data or args.study / "window_annotations" / args.base_partition / "consensus"
    quality = json.loads((root / "complete_quality.json").read_text(encoding="utf-8"))
    assert quality["status"] == "complete"
    rows = json.loads((root / "complete_sentences.json").read_text(encoding="utf-8"))
    validation_authors = sorted({r["author"] for r in rows})
    extra_hash = None
    if args.extra_data:
        extra = json.loads(args.extra_data.read_text(encoding="utf-8"))
        assert not {r["author"] for r in extra} & set(validation_authors)
        assert not {r["book_id"] for r in extra} & {r["book_id"] for r in rows}
        rows = rows + extra
        extra_hash = hashlib.sha256(args.extra_data.read_bytes()).hexdigest()
    original_rows = rows
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    encoded, kept, audit = encode_rows(rows, tokenizer, args.max_length)
    rows = [rows[i] for i in kept]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tokenization_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    config = dict(
        model_dir=str(args.model_dir.resolve()),
        finetune=args.finetune,
        seed=args.seed,
        epochs=args.epochs,
        checkpoint_selection="fixed last epoch",
        learning_rate_encoder=args.lr,
        learning_rate_head=0.001,
        max_length=args.max_length,
        batch_size=args.batch_size,
        effective_batch=16,
        feature_ids=FEATURE_IDS,
        device=device,
        annotation="assistant consensus, not human gold",
        sentence_file_sha256=hashlib.sha256(
            (root / "complete_sentences.json").read_bytes()
        ).hexdigest(),
        raw_sentences=len(original_rows),
        encoded_sentences=len(rows),
        mode=args.mode,
        extra_training_sha256=extra_hash,
        validation_authors=validation_authors,
        training_pool_authors=sorted({r["author"] for r in rows}),
        training_pool_books=sorted({r["book_id"] for r in rows}),
        base_partition=args.base_partition,
        pooling=args.pooling,
        base_data=str(root.resolve()),
        label_policy=quality.get("policy", "window_v3"),
        code_sha256={
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in [
                "train_sentence_student.py",
                "student_data.py",
                "semantic_model.py",
                "text_encoding.py",
                "feature_schema.py",
            ]
        },
    )
    (args.output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.mode == "cv":
        oof = np.full((len(rows), len(FEATURE_IDS)), np.nan, dtype=np.float32)
        folds = []
        for fi, author in enumerate(validation_authors):
            train_idx = [i for i, r in enumerate(rows) if r["author"] != author]
            val_idx = [i for i, r in enumerate(rows) if r["author"] == author]
            assert not {rows[i]["book_id"] for i in train_idx} & {
                rows[i]["book_id"] for i in val_idx
            }
            print("FOLD", fi, author, "train", len(train_idx), "val", len(val_idx), flush=True)
            model, eligible, history = train_one(
                rows,
                encoded,
                train_idx,
                val_idx,
                tokenizer,
                args.model_dir,
                args.finetune,
                args.lr,
                args.epochs,
                args.seed,
                device,
                args.batch_size,
                args.pooling,
            )
            scores = predict(
                model, [encoded[i] for i in val_idx], tokenizer, device, args.batch_size
            )
            active = np.asarray([r["active"] for r in eligible])
            scores[:, ~active] = np.nan
            oof[val_idx] = scores
            fold = dict(
                author=author,
                train_books=sorted({rows[i]["book_id"] for i in train_idx}),
                validation_books=sorted({rows[i]["book_id"] for i in val_idx}),
                eligible=eligible,
                history=history,
                metrics=score_predictions([rows[i] for i in val_idx], scores, active),
            )
            folds.append(fold)
            (args.output / f"fold_{fi}.json").write_text(
                json.dumps(fold, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            np.savez_compressed(
                args.output / "oof_predictions.npz",
                ids=np.asarray([r["id"] for r in rows]),
                scores=oof,
            )
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        summary = score_predictions(rows, oof, np.isfinite(oof).any(axis=0))
        (args.output / "summary.json").write_text(
            json.dumps(
                dict(
                    metrics=summary,
                    folds=len(folds),
                    caveat="development model comparison; final authors not evaluated",
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("COMPLETE", json.dumps(summary, ensure_ascii=False), flush=True)
    else:
        model, eligible, history = train_one(
            rows,
            encoded,
            list(range(len(rows))),
            [],
            tokenizer,
            args.model_dir,
            args.finetune,
            args.lr,
            args.epochs,
            args.seed,
            device,
            args.batch_size,
            args.pooling,
        )
        model.encoder.save_pretrained(args.output / "encoder", safe_serialization=True)
        tokenizer.save_pretrained(args.output / "tokenizer")
        torch.save(model.head.cpu().state_dict(), args.output / "head.pt")
        (args.output / "training_summary.json").write_text(
            json.dumps(dict(eligible=eligible, history=history), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        print("FULL MODEL SAVED", args.output, flush=True)
    (args.output / "execution.json").write_text(
        json.dumps(
            dict(
                wall_seconds=time.perf_counter() - wall_start,
                device=device,
                torch_version=torch.__version__,
                gpu_name=torch.cuda.get_device_name() if device == "cuda" else None,
                finished=True,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["cv", "full"], default="cv")
    p.add_argument("--finetune", action="store_true")
    p.add_argument("--lr", type=float, default=3e-05)
    p.add_argument("--extra-data", type=Path)
    p.add_argument(
        "--base-partition",
        choices=[
            "development",
            "modern_train_extra",
            "modern_train_expanded",
            "modern_train_stage1",
        ],
        default="development",
    )
    p.add_argument(
        "--base-data",
        type=Path,
        help="Versioned consensus directory; same development author folds",
    )
    p.add_argument("--pooling", choices=["all", "target"], default="all")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8, 16], default=8)
    p.add_argument("--max-length", type=int, default=256)
    main(p.parse_args())
