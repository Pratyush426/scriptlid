"""Phase 2 (Step 2.2): Forced alignment on clean audio via torchaudio MMS_FA (F3, F8, G2)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm


_AZ_RE = re.compile(r"[^a-z]")


def sanitize_for_mms_fa(word: str, allowed_chars: set[str]) -> str:
    """Keep only lowercase a-z characters present in MMS_FA dictionary."""
    cleaned = _AZ_RE.sub("", word.lower())
    cleaned = "".join(c for c in cleaned if c in allowed_chars)
    return cleaned if cleaned else "*"


def read_segment_16k(wav_path: str, start_sec: float, end_sec: float) -> torch.Tensor:
    info = sf.info(wav_path)
    sr = info.samplerate
    s_frame = max(0, int(start_sec * sr))
    e_frame = min(info.frames, int(end_sec * sr))
    wav, _ = sf.read(wav_path, start=s_frame, stop=e_frame, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    tensor = torch.from_numpy(wav).unsqueeze(0)
    if sr != 16000:
        tensor = torchaudio.functional.resample(tensor, sr, 16000)
    return tensor


def align_utterance(
    waveform: torch.Tensor,
    tokens_for_fa: list[str],
    model: torch.nn.Module,
    tokenizer: Any,
    aligner: Any,
    device: str,
) -> list[dict[str, float]]:
    """Return per-word start_sec, end_sec (relative to utterance start), and mean score."""
    with torch.inference_mode():
        emission, _ = model(waveform.to(device))
        tokenized = tokenizer(tokens_for_fa)
        spans = aligner(emission[0].cpu(), tokenized)

    num_frames = emission.size(1)
    duration_sec = waveform.size(1) / 16000.0
    ratio = duration_sec / max(1, num_frames)

    out: list[dict[str, float]] = []
    for word_spans in spans:
        if not word_spans:
            out.append({"start_sec": 0.0, "end_sec": 0.0, "score": 0.0})
            continue
        start_f = word_spans[0].start
        end_f = word_spans[-1].end
        score = sum(s.score for s in word_spans) / len(word_spans)
        out.append(
            {
                "start_sec": round(start_f * ratio, 4),
                "end_sec": round(end_f * ratio, 4),
                "score": round(float(score), 4),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MMS_FA forced alignment on clean audio.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--split", choices=["train", "dev", "blind"], default="dev")
    parser.add_argument("--max-hours", type=float, default=0.5, help="0 = full split.")
    parser.add_argument("--min-score", type=float, default=0.1, help="F3 low-confidence threshold.")
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase2"))
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_jsonl or Path(f"cache/aligned_{args.split}.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    bundle = torchaudio.pipelines.MMS_FA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bundle.get_model(with_star=True).to(device).eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    allowed = set(bundle.get_dict().keys()) - {"-", "*"}

    rows = [
        json.loads(l)
        for l in args.manifest.open("r", encoding="utf-8")
        if l.strip()
    ]
    rows = [r for r in rows if r["core_split"] == args.split]

    if args.max_hours > 0:
        subset = []
        acc = 0.0
        for r in rows:
            subset.append(r)
            acc += r["duration_sec"] / 3600.0
            if acc >= args.max_hours:
                break
        rows = subset

    t0 = time.time()
    kept = 0
    excl_rows: list[dict[str, str]] = []
    removed_sec = 0.0
    total_sec = sum(r["duration_sec"] for r in rows)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in tqdm(rows, desc=f"MMS_FA ({args.split})"):
            fa_tokens = [sanitize_for_mms_fa(w, allowed) for w in r["romanised_words"]]
            if not fa_tokens:
                excl_rows.append({"split": args.split, "utt_id": r["utt_id"], "reason": "no_alignable_tokens"})
                removed_sec += r["duration_sec"]
                continue
            try:
                wav = read_segment_16k(r["wav_path"], r["start_sec"], r["end_sec"])
                if wav.size(1) < 400:
                    excl_rows.append({"split": args.split, "utt_id": r["utt_id"], "reason": "too_short_for_fa"})
                    removed_sec += r["duration_sec"]
                    continue
                word_times = align_utterance(wav, fa_tokens, model, tokenizer, aligner, device)
                mean_score = sum(w["score"] for w in word_times) / max(1, len(word_times))
                if mean_score < args.min_score:
                    excl_rows.append({"split": args.split, "utt_id": r["utt_id"], "reason": f"low_fa_score:{mean_score:.3f}"})
                    removed_sec += r["duration_sec"]
                    continue
                out_r = dict(r)
                out_r["word_alignments"] = word_times
                out_r["fa_mean_score"] = round(mean_score, 4)
                f.write(json.dumps(out_r, ensure_ascii=False) + "\n")
                kept += 1
            except Exception as exc:
                excl_rows.append({"split": args.split, "utt_id": r["utt_id"], "reason": f"fa_error:{exc}"})
                removed_sec += r["duration_sec"]

    elapsed = time.time() - t0
    excl_path = args.results_dir / f"align_exclusions_{args.split}.csv"
    with excl_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "utt_id", "reason"])
        writer.writeheader()
        writer.writerows(excl_rows)

    summary = {
        "split": args.split,
        "device": device,
        "input_utts": len(rows),
        "input_hours": round(total_sec / 3600.0, 4),
        "aligned_utts": kept,
        "excluded_utts": len(excl_rows),
        "removed_hours": round(removed_sec / 3600.0, 4),
        "wall_seconds": round(elapsed, 2),
        "rtf": round(elapsed / max(1e-6, total_sec), 4),
    }
    (args.results_dir / f"align_summary_{args.split}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
