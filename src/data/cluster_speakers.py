"""Phase 1 (Step 1.4): Recording-level ECAPA-TDNN speaker clustering with embedding cache."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm


def assert_no_speaker_leakage(
    train_speakers: set[str], eval_speakers: set[str]
) -> None:
    """Assert zero speaker overlap between any train and eval/test fold."""
    shared = train_speakers & eval_speakers
    if shared:
        raise AssertionError(f"Speaker leakage detected: {sorted(shared)[:10]}")


def read_segment(wav_path: str, start_sec: float, end_sec: float) -> np.ndarray:
    info = sf.info(wav_path)
    sr = info.samplerate
    start_frame = max(0, int(start_sec * sr))
    stop_frame = min(info.frames, int(end_sec * sr))
    wav, _ = sf.read(wav_path, start=start_frame, stop=stop_frame, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def extract_and_cache_embeddings(
    rows: list[dict[str, Any]], model_id: str, cache_path: Path
) -> tuple[list[tuple[str, str]], np.ndarray]:
    from speechbrain.inference.speaker import EncoderClassifier

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = EncoderClassifier.from_hparams(
        source=model_id,
        run_opts={"device": device},
    )

    by_rec: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_rec.setdefault((r["split"], r["rec_id"]), []).append(r)

    rec_keys: list[tuple[str, str]] = []
    rec_embs: list[np.ndarray] = []
    for key in tqdm(sorted(by_rec), desc="ECAPA embeddings"):
        segs = [r for r in by_rec[key] if 2.0 <= r["duration_sec"] <= 6.0]
        if not segs:
            segs = sorted(by_rec[key], key=lambda x: abs(x["duration_sec"] - 4.0))[:1]
        else:
            segs = segs[:1]

        s = segs[0]
        end_capped = min(s["end_sec"], s["start_sec"] + 5.0)
        wav = read_segment(s["wav_path"], s["start_sec"], end_capped)
        if len(wav) < 1600:
            continue
        tensor = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = classifier.encode_batch(tensor).squeeze().cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        rec_keys.append(key)
        rec_embs.append(emb)

    X = np.vstack(rec_embs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        splits=np.array([k[0] for k in rec_keys]),
        rec_ids=np.array([k[1] for k in rec_keys]),
        embeddings=X,
    )
    return rec_keys, X


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster MUCS recordings by speaker with ECAPA-TDNN.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--cache-path", type=Path, default=Path("cache/ecapa_586.npz"))
    parser.add_argument("--threshold", type=float, default=None, help="Override distance_threshold.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with (manifests_dir / "mucs_clean.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    by_rec_counts: dict[tuple[str, str], int] = {}
    for r in rows:
        k = (r["split"], r["rec_id"])
        by_rec_counts[k] = by_rec_counts.get(k, 0) + 1

    if args.cache_path.exists():
        data = np.load(args.cache_path)
        rec_keys = list(zip(data["splits"].tolist(), data["rec_ids"].tolist()))
        X = data["embeddings"]
        print(f"[cache] Loaded {len(rec_keys)} embeddings from {args.cache_path}")
    else:
        rec_keys, X = extract_and_cache_embeddings(
            rows, cfg["speaker_clustering"]["model_id"], args.cache_path
        )

    thresh = (
        args.threshold
        if args.threshold is not None
        else float(cfg["speaker_clustering"]["distance_threshold"])
    )
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=thresh,
    )
    labels = clustering.fit_predict(X)
    rec_to_cluster = {k: f"spk_{cid:04d}" for k, cid in zip(rec_keys, labels)}

    out_csv = results_dir / "speaker_clusters.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "rec_id", "speaker_cluster", "num_utts"])
        writer.writeheader()
        for k in rec_keys:
            writer.writerow(
                {
                    "split": k[0],
                    "rec_id": k[1],
                    "speaker_cluster": rec_to_cluster[k],
                    "num_utts": by_rec_counts[k],
                }
            )
    print(f"Threshold={thresh} -> {len(set(labels))} clusters across {len(rec_keys)} recordings -> {out_csv}")


if __name__ == "__main__":
    main()
