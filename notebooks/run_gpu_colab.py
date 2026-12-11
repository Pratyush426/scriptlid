"""Run GPU-heavy Phase 2-4 stages on Google Colab / Kaggle T4 GPU.

Usage on Colab/Kaggle after cloning repo and placing data/manifests/mucs_core_labeled.jsonl + audio:
    python notebooks/run_gpu_colab.py --stage all
"""

from __future__ import annotations

import argparse
import subprocess


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["align", "xlsr", "whisper", "all"], default="all")
    parser.add_argument("--whisper-model", default="openai/whisper-medium")
    args = parser.parse_args()

    if args.stage in ("align", "all"):
        for split in ("dev", "train", "blind"):
            run(["python", "-m", "src.align.forced_align", "--split", split, "--max-hours", "0"])

    if args.stage in ("xlsr", "all"):
        for split in ("train", "dev", "blind"):
            run([
                "python", "-m", "src.acoustic.a1_xlsr_probe",
                "--mode", "extract",
                "--aligned-jsonl", f"cache/aligned_{split}.jsonl",
                "--out-npz", f"cache/xlsr_{split}_full.npz",
            ])
        # Flaw 4: isolated-word XLS-R ablation on dev & blind
        for split in ("dev", "blind"):
            run([
                "python", "-m", "src.acoustic.a1_xlsr_probe",
                "--mode", "extract",
                "--aligned-jsonl", f"cache/aligned_{split}.jsonl",
                "--out-npz", f"cache/xlsr_{split}_isolated.npz",
                "--isolated",
            ])

    if args.stage in ("whisper", "all"):
        for split in ("dev", "blind"):
            for lang in ("auto", "hi"):
                run([
                    "python", "-m", "src.text.asr_whisper",
                    "--split", split,
                    "--model-id", args.whisper_model,
                    "--language", lang,
                    "--out-jsonl", f"cache/whisper_{split}_{lang}_clean.jsonl",
                    "--summary-json", f"results/phase3/whisper_{split}_{lang}_clean.json",
                ])


if __name__ == "__main__":
    main()
