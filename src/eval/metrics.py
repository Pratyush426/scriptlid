"""Phase 2-5: Core evaluation metrics (macro-F1, SDR, Script Gap, ASR script policy, Levenshtein alignment)."""

from __future__ import annotations

from typing import Sequence

from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from src.align.normalise import word_script


def filter_binary(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Exclude OTHER tokens from binary HI/EN evaluation (F5)."""
    yt, yp = [], []
    for t, p in zip(y_true, y_pred):
        if t in ("HI", "EN"):
            yt.append(t)
            yp.append(p if p in ("HI", "EN") else "HI")
    return yt, yp


def compute_lid_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    """Compute macro-F1, balanced accuracy, and per-language recall on HI/EN tokens."""
    yt, yp = filter_binary(y_true, y_pred)
    if not yt:
        return {"macro_f1": 0.0, "balanced_acc": 0.0, "recall_hi": 0.0, "recall_en": 0.0, "n": 0}
    macro_f1 = float(f1_score(yt, yp, labels=["HI", "EN"], average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    rec_hi, rec_en = recall_score(yt, yp, labels=["HI", "EN"], average=None, zero_division=0)
    return {
        "macro_f1": round(macro_f1, 4),
        "balanced_acc": round(bal_acc, 4),
        "recall_hi": round(float(rec_hi), 4),
        "recall_en": round(float(rec_en), 4),
        "n": len(yt),
    }


def compute_sdr(
    y_true: Sequence[str],
    pred_nat: Sequence[str],
    pred_swap: Sequence[str],
) -> dict[str, float]:
    """Compute Script Dependence Rate (overall & by true language) and Script Gap."""
    flips = []
    flips_en = []
    flips_hi = []
    for t, pn, ps in zip(y_true, pred_nat, pred_swap):
        if t not in ("HI", "EN"):
            continue
        changed = int(pn != ps)
        flips.append(changed)
        if t == "EN":
            flips_en.append(changed)
        else:
            flips_hi.append(changed)

    f1_nat = compute_lid_metrics(y_true, pred_nat)["macro_f1"]
    f1_swap = compute_lid_metrics(y_true, pred_swap)["macro_f1"]
    return {
        "sdr": round(sum(flips) / max(1, len(flips)), 4),
        "sdr_en_to_dev": round(sum(flips_en) / max(1, len(flips_en)), 4),
        "sdr_hi_to_lat": round(sum(flips_hi) / max(1, len(flips_hi)), 4),
        "script_gap": round(f1_nat - f1_swap, 4),
        "n": len(flips),
    }


def levenshtein_align_words(
    ref_rom: Sequence[str], hyp_rom: Sequence[str]
) -> list[tuple[int | None, int | None]]:
    """Align reference and hypothesis romanised word lists via minimum edit distance (F10).

    Returns list of (ref_idx, hyp_idx) pairs; None indicates insertion or deletion.
    """
    n, m = len(ref_rom), len(hyp_rom)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0=diag, 1=up(del), 2=left(ins)
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_rom[i - 1] == hyp_rom[j - 1] else 1
            sub = dp[i - 1][j - 1] + cost
            dele = dp[i - 1][j] + 1
            ins = dp[i][j - 1] + 1
            best = min(sub, dele, ins)
            dp[i][j] = best
            if best == sub:
                back[i][j] = 0
            elif best == dele:
                back[i][j] = 1
            else:
                back[i][j] = 2

    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        b = back[i][j]
        if i > 0 and j > 0 and b == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or b == 1):
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def compute_asr_script_policy(
    gold_labels: Sequence[str],
    ref_rom: Sequence[str],
    hyp_words: Sequence[str],
    hyp_rom: Sequence[str],
) -> dict[str, float]:
    """Compute share of matched gold-EN in Devanagari and gold-HI in Latin, plus deletion rate."""
    pairs = levenshtein_align_words(ref_rom, hyp_rom)
    en_matched = en_in_dev = 0
    hi_matched = hi_in_lat = 0
    deletions = 0
    ref_total = 0

    for r_idx, h_idx in pairs:
        if r_idx is None:
            continue
        lbl = gold_labels[r_idx]
        if lbl not in ("HI", "EN"):
            continue
        ref_total += 1
        if h_idx is None:
            deletions += 1
            continue
        scr = word_script(hyp_words[h_idx])
        if lbl == "EN":
            en_matched += 1
            if scr == "Devanagari":
                en_in_dev += 1
        elif lbl == "HI":
            hi_matched += 1
            if scr == "Latin":
                hi_in_lat += 1

    return {
        "en_in_dev_rate": round(en_in_dev / max(1, en_matched), 4),
        "hi_in_lat_rate": round(hi_in_lat / max(1, hi_matched), 4),
        "deletion_rate": round(deletions / max(1, ref_total), 4),
        "en_matched": en_matched,
        "hi_matched": hi_matched,
    }
