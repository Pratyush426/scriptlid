"""Train and evaluate a pretrained multilingual transformer (XLM-R / MuRIL) for word-level LID (natural vs script-randomised)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.align.normalise import word_script
from src.eval.metrics import compute_lid_metrics, compute_sdr
from src.text.script_intervention import render_word
from src.text.script_randomised import build_en_to_dev_map, script_randomise_tokens

LABEL2ID = {"HI": 0, "EN": 1}
ID2LABEL = {0: "HI", 1: "EN"}


class WordLIDDataset(Dataset):
    def __init__(self, samples: list[tuple[list[str], list[str]]], tokenizer: Any, max_len: int = 128) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        words, labels = self.samples[idx]
        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
        )
        word_ids = enc.word_ids()
        label_ids = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid != prev_wid:
                lbl = labels[wid]
                label_ids.append(LABEL2ID[lbl] if lbl in LABEL2ID else -100)
            else:
                label_ids.append(-100)
            prev_wid = wid
        enc["labels"] = label_ids
        return {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}


def ensure_comi_lingua_clean(
    cl_path: Path,
    mucs_labeled: Path,
    raw_comi_dir: Path = Path("data/raw/comi_lingua"),
) -> None:
    """Build comi_lingua_clean.jsonl from raw HF dataset + mucs_blind if missing."""
    if cl_path.exists():
        return
    from datasets import load_from_disk
    from src.data.check_overlap import normalise_for_overlap
    from src.data.filter_overlaps import majority_vote_tokens

    cl = load_from_disk(str(raw_comi_dir))
    cl_test_norm = {normalise_for_overlap(s) for s in cl["test"]["Sentences"]}
    blind_norm = set()
    for line in mucs_labeled.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("core_split") == "blind":
            blind_norm.add(normalise_for_overlap(r.get("transcript", " ".join(r.get("words", [])))))

    cl_path.parent.mkdir(parents=True, exist_ok=True)
    seen_train: set[str] = set()
    seen_test: set[str] = set()
    with cl_path.open("w", encoding="utf-8") as f:
        for row in cl["train"]:
            norm = normalise_for_overlap(row["Sentences"])
            if not norm or norm in cl_test_norm or norm in blind_norm or norm in seen_train:
                continue
            seen_train.add(norm)
            f.write(json.dumps({"split": "train", "sentence": row["Sentences"], "tokens": majority_vote_tokens(row)}, ensure_ascii=False) + "\n")
        for row in cl["test"]:
            norm = normalise_for_overlap(row["Sentences"])
            if not norm or norm in blind_norm or norm in seen_test:
                continue
            seen_test.add(norm)
            f.write(json.dumps({"split": "test", "sentence": row["Sentences"], "tokens": majority_vote_tokens(row)}, ensure_ascii=False) + "\n")


def load_comi_samples(
    cl_path: Path,
    split: str,
    en_to_dev: dict[str, str],
    randomise: bool = False,
    seed: int = 42,
) -> list[tuple[list[str], list[str]]]:
    rng = random.Random(seed)
    samples = []
    for line in cl_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] != split:
            continue
        words = [t["token"] for t in row["tokens"]]
        labels = [t["label"].upper() for t in row["tokens"]]
        if not words:
            continue
        if randomise:
            words = script_randomise_tokens(words, en_to_dev, rng, p_swap=0.5)
        samples.append((words, labels))
    return samples


def train_model(
    model_id: str,
    samples: list[tuple[list[str], list[str]]],
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 3e-5,
    seed: int = 42,
) -> tuple[Any, Any]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(
        model_id, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    ds = WordLIDDataset(samples, tokenizer)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        for batch in dl:
            opt.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(**batch)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
        print(f"Epoch {ep + 1}/{epochs} loss={total_loss / max(1, len(dl)):.4f}")
    return tokenizer, model


@torch.no_grad()
def predict_words_list(
    words_list: list[list[str]],
    tokenizer: Any,
    model: Any,
    batch_size: int = 64,
) -> list[list[str]]:
    device = next(model.parameters()).device
    model.eval()
    preds_all: list[list[str]] = []
    for i in range(0, len(words_list), batch_size):
        chunk = words_list[i : i + batch_size]
        enc = tokenizer(
            chunk,
            is_split_into_words=True,
            truncation=True,
            max_length=128,
            padding=True,
            return_tensors="pt",
        )
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).logits.cpu()
        pred_ids = logits.argmax(dim=-1)
        for b_idx, words in enumerate(chunk):
            wids = enc.word_ids(batch_index=b_idx)
            row_preds = ["HI"] * len(words)
            seen = set()
            for tok_idx, wid in enumerate(wids):
                if wid is not None and wid not in seen and wid < len(words):
                    seen.add(wid)
                    row_preds[wid] = ID2LABEL[int(pred_ids[b_idx, tok_idx])]
            preds_all.append(row_preds)
    return preds_all


def eval_on_mucs_blind(
    rows: list[dict[str, Any]],
    en_to_dev: dict[str, str],
    tokenizer: Any,
    model: Any,
) -> dict[str, Any]:
    y_true: list[str] = []
    nat_w, lat_w, swp_w = [], [], []
    for r in rows:
        if not r["words"]:
            continue
        y_true.extend(r["word_labels"])
        nat_w.append(r["words"])
        lat_w.append([render_word(w, "all_lat", en_to_dev) for w in r["words"]])
        swp_w.append([render_word(w, "swapped", en_to_dev) for w in r["words"]])

    p_nat = [p for row in predict_words_list(nat_w, tokenizer, model) for p in row]
    p_lat = [p for row in predict_words_list(lat_w, tokenizer, model) for p in row]
    p_swp = [p for row in predict_words_list(swp_w, tokenizer, model) for p in row]

    return {
        "natural": compute_lid_metrics(y_true, p_nat),
        "all_latin": compute_lid_metrics(y_true, p_lat),
        "swapped": compute_lid_metrics(y_true, p_swp),
        "sdr_nat_vs_all_latin": compute_sdr(y_true, p_nat, p_lat),
        "sdr_nat_vs_swapped": compute_sdr(y_true, p_nat, p_swp),
    }


def eval_on_comi_test(
    samples: list[tuple[list[str], list[str]]],
    tokenizer: Any,
    model: Any,
) -> dict[str, Any]:
    words_list = [w for w, _ in samples]
    preds_list = predict_words_list(words_list, tokenizer, model)
    yt, yp, mismatch_t, mismatch_p = [], [], [], []
    for (words, labels), preds in zip(samples, preds_list):
        for w, l, p in zip(words, labels, preds):
            if l not in ("HI", "EN"):
                continue
            yt.append(l)
            yp.append(p)
            scr = word_script(w)
            if (l == "EN" and scr == "Devanagari") or (l == "HI" and scr == "Latin"):
                mismatch_t.append(l)
                mismatch_p.append(p)
    return {
        "overall": compute_lid_metrics(yt, yp),
        "script_mismatched_combined": compute_lid_metrics(mismatch_t, mismatch_p),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate XLM-R/MuRIL on natural vs script-randomised LID.")
    parser.add_argument("--model-id", default="xlm-roberta-base")
    parser.add_argument("--comi-lingua", type=Path, default=Path("data/manifests/comi_lingua_clean.jsonl"))
    parser.add_argument("--mucs-labeled", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=Path("results/phase2/en_in_dev_lexicon.json"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out-json", type=Path, default=Path("results/phase5/xlmr_blind_summary.json"))
    args = parser.parse_args()

    ensure_comi_lingua_clean(args.comi_lingua, args.mucs_labeled)
    en_to_dev = build_en_to_dev_map(args.lexicon)
    tr_nat = load_comi_samples(args.comi_lingua, "train", en_to_dev, randomise=False)
    tr_rnd = load_comi_samples(args.comi_lingua, "train", en_to_dev, randomise=True)
    te_comi = load_comi_samples(args.comi_lingua, "test", en_to_dev, randomise=False)
    blind_rows = [
        r for r in (json.loads(l) for l in args.mucs_labeled.open("r", encoding="utf-8") if l.strip())
        if r["core_split"] == "blind"
    ]

    tok_n, mod_n = train_model(args.model_id, tr_nat, epochs=args.epochs)
    res_n = {
        "mucs_blind": eval_on_mucs_blind(blind_rows, en_to_dev, tok_n, mod_n),
        "comi_lingua_test": eval_on_comi_test(te_comi, tok_n, mod_n),
    }
    del mod_n
    torch.cuda.empty_cache()

    tok_r, mod_r = train_model(args.model_id, tr_rnd, epochs=args.epochs)
    res_r = {
        "mucs_blind": eval_on_mucs_blind(blind_rows, en_to_dev, tok_r, mod_r),
        "comi_lingua_test": eval_on_comi_test(te_comi, tok_r, mod_r),
    }

    report = {"model_id": args.model_id, "epochs": args.epochs, "natural_trained": res_n, "script_randomised": res_r}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
