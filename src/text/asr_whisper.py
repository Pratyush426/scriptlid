"""Phase 3-4: Whisper ASR wrapper (auto & hi) with word-level timestamps & script policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from src.acoustic.a1_xlsr_probe import read_audio_16k
from src.align.lexicon import romanise_itran_clean
from src.align.normalise import tokenise_words
from src.eval.metrics import compute_asr_script_policy


def run_whisper_split(
    manifest_jsonl: Path,
    split_filter: str,
    model_id: str,
    language: str | None,
    out_jsonl: Path,
    max_utts: int = 0,
) -> dict[str, Any]:
    """Run Whisper on clean or degraded utterances, caching raw Unicode text + word timestamps."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype).to(device)
    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=device,
        return_timestamps="word",
    )

    rows = [json.loads(l) for l in manifest_jsonl.open("r", encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("core_split", r.get("split")) == split_filter]
    if max_utts > 0:
        rows = rows[:max_utts]

    gen_kwargs = {"task": "transcribe"}
    if language and language != "auto":
        gen_kwargs["language"] = language

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    agg_gold: list[str] = []
    agg_ref_rom: list[str] = []
    agg_hyp_words: list[str] = []
    agg_hyp_rom: list[str] = []

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in tqdm(rows, desc=f"Whisper-{language or 'auto'} ({split_filter})"):
            wav = read_audio_16k(r["wav_path"], r["start_sec"], r["end_sec"])
            res = asr({"raw": wav, "sampling_rate": 16000}, generate_kwargs=gen_kwargs)
            hyp_text = res.get("text", "").strip()
            chunks = res.get("chunks", [])

            hyp_words = tokenise_words(hyp_text, lowercase_latin=False)
            hyp_rom = [romanise_itran_clean(w) or w.lower() for w in hyp_words]

            word_ts = [
                {
                    "text": c.get("text", "").strip(),
                    "start_sec": float(c["timestamp"][0] or 0.0),
                    "end_sec": float(c["timestamp"][1] or c["timestamp"][0] or 0.0),
                }
                for c in chunks
                if isinstance(c.get("timestamp"), (list, tuple))
            ]

            pol = compute_asr_script_policy(
                r["word_labels"], r["romanised_words"], hyp_words, hyp_rom
            )
            agg_gold.extend(r["word_labels"])
            agg_ref_rom.extend(r["romanised_words"])
            agg_hyp_words.extend(hyp_words)
            agg_hyp_rom.extend(hyp_rom)

            out_r = {
                "utt_id": r["utt_id"],
                "rec_id": r["rec_id"],
                "hyp_text": hyp_text,
                "hyp_words": hyp_words,
                "hyp_rom": hyp_rom,
                "word_timestamps": word_ts,
                "utt_policy": pol,
            }
            f.write(json.dumps(out_r, ensure_ascii=False) + "\n")

    summary = compute_asr_script_policy(agg_gold, agg_ref_rom, agg_hyp_words, agg_hyp_rom)
    summary["num_utts"] = len(rows)
    summary["model_id"] = model_id
    summary["language"] = language or "auto"
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Whisper ASR with word timestamps.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/mucs_core_labeled.jsonl"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--model-id", default="openai/whisper-small")
    parser.add_argument("--language", default="auto", choices=["auto", "hi", "en"])
    parser.add_argument("--max-utts", type=int, default=0)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()

    summary = run_whisper_split(
        args.manifest,
        args.split,
        args.model_id,
        None if args.language == "auto" else args.language,
        args.out_jsonl,
        max_utts=args.max_utts,
    )
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
