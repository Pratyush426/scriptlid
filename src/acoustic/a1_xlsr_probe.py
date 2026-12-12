"""Phase 3 (Step 3.1): Frozen XLS-R-300M acoustic probe (A1) + isolated-word context ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import soundfile as sf
import torch
import torchaudio
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from src.eval.metrics import compute_lid_metrics


def read_audio_16k(wav_path: str, start_sec: float, end_sec: float) -> np.ndarray:
    info = sf.info(wav_path)
    sr = info.samplerate
    s_f = max(0, int(start_sec * sr))
    e_f = min(info.frames, int(end_sec * sr))
    wav, _ = sf.read(wav_path, start=s_f, stop=e_f, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        t = torchaudio.functional.resample(torch.from_numpy(wav).unsqueeze(0), sr, 16000)
        wav = t.squeeze(0).numpy()
    return wav


def pool_word_features(
    hidden_states: torch.Tensor,
    duration_sec: float,
    word_spans: Sequence[dict[str, float]],
) -> np.ndarray:
    """Mean-pool encoder frames [T, D] over each word's [start_sec, end_sec] span."""
    T, D = hidden_states.shape
    feats = []
    for sp in word_spans:
        s_idx = max(0, min(T - 1, int((sp["start_sec"] / max(1e-6, duration_sec)) * T)))
        e_idx = max(s_idx + 1, min(T, int(np.ceil((sp["end_sec"] / max(1e-6, duration_sec)) * T))))
        vec = hidden_states[s_idx:e_idx].mean(dim=0).cpu().numpy()
        feats.append(vec)
    return np.vstack(feats) if feats else np.zeros((0, D), dtype=np.float32)


def extract_xlsr_features(
    aligned_jsonl: Path,
    model_id: str,
    layers: list[int],
    out_npz: Path,
    isolated_words: bool = False,
    max_utts: int = 0,
) -> None:
    """Extract and cache per-word XLS-R features for given layers (full-utt or isolated-word)."""
    if out_npz.exists():
        print(f"[cache] Already exists: {out_npz}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_ext = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    model = Wav2Vec2Model.from_pretrained(model_id, output_hidden_states=True).to(device).eval()

    rows = [json.loads(l) for l in aligned_jsonl.open("r", encoding="utf-8") if l.strip()]
    if max_utts > 0:
        rows = rows[:max_utts]

    per_layer: dict[int, list[np.ndarray]] = {l: [] for l in layers}
    labels_all: list[str] = []
    utt_ids_all: list[str] = []

    for r in tqdm(rows, desc=f"XLS-R ({'isolated' if isolated_words else 'full_utt'})"):
        wav = read_audio_16k(r["wav_path"], r["start_sec"], r["end_sec"])
        dur = len(wav) / 16000.0
        if dur < 0.05:
            continue

        valid_indices = [i for i, lbl in enumerate(r["word_labels"]) if lbl in ("HI", "EN")]
        if not valid_indices:
            continue

        if not isolated_words:
            inputs = feat_ext(wav, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                out = model(inputs.input_values.to(device))
            spans = [r["word_alignments"][i] for i in valid_indices]
            for l_idx in layers:
                hs = out.hidden_states[l_idx][0]
                per_layer[l_idx].append(pool_word_features(hs, dur, spans))
            for i in valid_indices:
                labels_all.append(r["word_labels"][i])
                utt_ids_all.append(r["utt_id"])
        else:
            # Isolated-word ablation (Flaw 4): encode each word clip independently (padded to >= 0.1s)
            for i in valid_indices:
                sp = r["word_alignments"][i]
                s_s = max(0, int(sp["start_sec"] * 16000))
                e_s = min(len(wav), int(sp["end_sec"] * 16000))
                clip = wav[s_s:e_s]
                if len(clip) < 1600:
                    clip = np.pad(clip, (0, 1600 - len(clip)))
                inputs = feat_ext(clip, sampling_rate=16000, return_tensors="pt")
                with torch.inference_mode():
                    out = model(inputs.input_values.to(device))
                for l_idx in layers:
                    hs = out.hidden_states[l_idx][0]
                    per_layer[l_idx].append(hs.mean(dim=0, keepdim=True).cpu().numpy())
                labels_all.append(r["word_labels"][i])
                utt_ids_all.append(r["utt_id"])

    save_dict: dict[str, Any] = {
        "labels": np.array(labels_all),
        "utt_ids": np.array(utt_ids_all),
    }
    for l_idx in layers:
        save_dict[f"layer_{l_idx}"] = np.vstack(per_layer[l_idx]).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **save_dict)
    print(f"Saved {len(labels_all)} word features -> {out_npz}")


def train_and_eval_probe(
    train_npz: Path,
    dev_npz: Path,
    layer: int,
    seeds: list[int],
    out_dir: Path,
) -> dict[str, Any]:
    """Train LR and small MLP across 3 seeds on frozen XLS-R features; report dev metrics."""
    tr = np.load(train_npz)
    dv = np.load(dev_npz)
    X_tr, y_tr = tr[f"layer_{layer}"], tr["labels"]
    X_dv, y_dv = dv[f"layer_{layer}"], dv["labels"]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_dv_s = scaler.transform(X_dv)
    le = LabelEncoder()
    y_tr_int = le.fit_transform(y_tr)

    results: dict[str, Any] = {"layer": layer, "lr": [], "mlp": []}
    for seed in seeds:
        lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)
        lr.fit(X_tr_s, y_tr)
        m_lr = compute_lid_metrics(y_dv.tolist(), lr.predict(X_dv_s).tolist())
        results["lr"].append({"seed": seed, **m_lr})

        mlp = MLPClassifier(
            hidden_layer_sizes=(256,),
            max_iter=50,
            early_stopping=True,
            random_state=seed,
        )
        mlp.fit(X_tr_s, y_tr_int)
        mlp_preds = le.inverse_transform(mlp.predict(X_dv_s))
        m_mlp = compute_lid_metrics(y_dv.tolist(), mlp_preds.tolist())
        results["mlp"].append({"seed": seed, **m_mlp})

    # Save last seed + scaler for downstream evaluation
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "lr": lr, "mlp": mlp, "mlp_label_encoder": le, "layer": layer}, out_dir / f"a1_layer{layer}.joblib")
    return results


def eval_probe(model_joblib: Path, eval_npz: Path) -> dict[str, Any]:
    """Evaluate a saved A1 probe bundle on an extracted feature archive."""
    bundle = joblib.load(model_joblib)
    layer = int(bundle["layer"])
    ev = np.load(eval_npz)
    X_ev = bundle["scaler"].transform(ev[f"layer_{layer}"])
    y_ev = ev["labels"].tolist()
    lr_preds = bundle["lr"].predict(X_ev).tolist()
    mlp_preds = bundle["mlp_label_encoder"].inverse_transform(bundle["mlp"].predict(X_ev)).tolist()
    return {
        "layer": layer,
        "eval_npz": str(eval_npz),
        "n": len(y_ev),
        "lr": compute_lid_metrics(y_ev, lr_preds),
        "mlp": compute_lid_metrics(y_ev, mlp_preds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract XLS-R-300M features and train A1 probe.")
    parser.add_argument("--mode", choices=["extract", "train", "eval"], required=True)
    parser.add_argument("--aligned-jsonl", type=Path)
    parser.add_argument("--model-id", default="facebook/wav2vec2-xls-r-300m")
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--out-npz", type=Path)
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--max-utts", type=int, default=0)
    parser.add_argument("--train-npz", type=Path)
    parser.add_argument("--dev-npz", type=Path)
    parser.add_argument("--model-joblib", type=Path)
    parser.add_argument("--eval-npz", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase3"))
    args = parser.parse_args()

    if args.mode == "extract":
        extract_xlsr_features(
            args.aligned_jsonl,
            args.model_id,
            args.layers,
            args.out_npz,
            isolated_words=args.isolated,
            max_utts=args.max_utts,
        )
    elif args.mode == "train":
        res = train_and_eval_probe(args.train_npz, args.dev_npz, args.layer, args.seeds, args.results_dir)
        (args.results_dir / f"a1_dev_layer{args.layer}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    else:
        res = eval_probe(args.model_joblib, args.eval_npz)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
