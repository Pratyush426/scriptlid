"""Phase 3-4: Whisper ASR wrapper (auto & hi) with word-level timestamps & script policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from src.acoustic.a1_xlsr_probe import read_audio_16k
from src.align.lexicon import romanise_itran_clean
from src.align.normalise import tokenise_words
from src.eval.metrics import compute_asr_script_policy


def _map_faster_whisper_name(model_id: str) -> str:
    """Map HuggingFace Whisper model IDs to faster-whisper model names."""
    if model_id.startswith("openai/whisper-"):
        return model_id.removeprefix("openai/whisper-")
    return model_id


def run_whisper_split(
    manifest_jsonl: Path,
    split_filter: str,
    model_id: str,
    language: str | None,
    out_jsonl: Path,
    max_utts: int = 0,
) -> dict[str, Any]:
    """Run Whisper on clean or degraded utterances, caching raw Unicode text + word timestamps."""
    rows = [json.loads(l) for l in manifest_jsonl.open("r", encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("core_split", r.get("split")) == split_filter]
    if max_utts > 0:
        rows = rows[:max_utts]

    lang_arg = None if (not language or language == "auto") else language

    fw_model = None
    asr = None
    try:
        from faster_whisper import WhisperModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        fw_model = WhisperModel(
            _map_faster_whisper_name(model_id),
            device=device,
            compute_type=compute_type,
        )
    except ImportError:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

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
            batch_size=8,
            return_timestamps="word",
        )

    gen_kwargs: dict[str, Any] = {
        "task": "transcribe",
        "max_new_tokens": 192,
        "num_beams": 1,
        "condition_on_prev_tokens": False,
    }
    if lang_arg:
        gen_kwargs["language"] = lang_arg

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    agg_gold: list[str] = []
    agg_ref_rom: list[str] = []
    agg_hyp_words: list[str] = []
    agg_hyp_rom: list[str] = []

    def _record_row(r: dict[str, Any], hyp_text: str, word_ts: list[dict[str, Any]], f_out: Any) -> None:
        hyp_words = tokenise_words(hyp_text, lowercase_latin=False)
        hyp_rom = [romanise_itran_clean(w) or w.lower() for w in hyp_words]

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
        f_out.write(json.dumps(out_r, ensure_ascii=False) + "\n")

    with out_jsonl.open("w", encoding="utf-8") as f:
        if fw_model is not None:
            for r in tqdm(rows, desc=f"Whisper-{language or 'auto'} ({split_filter})"):
                wav = read_audio_16k(r["wav_path"], r["start_sec"], r["end_sec"])
                segments, _ = fw_model.transcribe(
                    wav,
                    language=lang_arg,
                    task="transcribe",
                    beam_size=1,
                    word_timestamps=True,
                    condition_on_previous_text=False,
                )
                seg_texts: list[str] = []
                word_ts: list[dict[str, Any]] = []
                for seg in segments:
                    if seg.text:
                        seg_texts.append(seg.text.strip())
                    if seg.words:
                        for w in seg.words:
                            word_ts.append(
                                {
                                    "text": w.word.strip(),
                                    "start_sec": float(w.start),
                                    "end_sec": float(w.end),
                                }
                            )
                _record_row(r, " ".join(seg_texts).strip(), word_ts, f)
        else:
            batch_size = 8
            for i in tqdm(range(0, len(rows), batch_size), desc=f"Whisper-{language or 'auto'} ({split_filter})"):
                batch = rows[i : i + batch_size]
                inputs = [
                    {"raw": read_audio_16k(r["wav_path"], r["start_sec"], r["end_sec"]), "sampling_rate": 16000}
                    for r in batch
                ]
                results = asr(inputs, generate_kwargs=gen_kwargs, batch_size=len(batch))
                for r, res in zip(batch, results):
                    hyp_text = res.get("text", "").strip()
                    chunks = res.get("chunks", [])
                    word_ts = [
                        {
                            "text": c.get("text", "").strip(),
                            "start_sec": float(c["timestamp"][0] or 0.0),
                            "end_sec": float(c["timestamp"][1] or c["timestamp"][0] or 0.0),
                        }
                        for c in chunks
                        if isinstance(c.get("timestamp"), (list, tuple))
                    ]
                    _record_row(r, hyp_text, word_ts, f)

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
