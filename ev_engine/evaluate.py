"""
Honest evaluation of the live win-probability (moneyline) models.

model_training.py scores each model on a random 20% of rows. Every game
contributes dozens of game-state rows that share one outcome, so a random
row split puts pieces of the same game in both train and test, and the
test score comes out better than the model really is.

This script holds out a whole season instead: train on the earlier
seasons, test on the latest one the model has never seen. It compares
the full model with two simple baselines, reports the leaky random-split
score next to the honest one, breaks accuracy down by game phase, and
draws a calibration chart.

Usage:
    python -m ev_engine.evaluate                    # MLB and NBA
    python -m ev_engine.evaluate --sport nba
    python -m ev_engine.evaluate --test-season 2024
    python -m ev_engine.evaluate --data-dir path/to/data

Writes:
    results/<sport>_metrics.json
    charts/<sport>_calibration.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from ev_engine.model_training import (  # noqa: E402
    MLB_BASE_FEATURES,
    NBA_BASE_FEATURES,
    _add_mlb_derived,
    make_logreg_pipeline,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent

SPORTS = {
    "mlb": {
        "features": MLB_BASE_FEATURES,
        "game_col": "game_pk",
        "phase_col": "inning",
        # innings 1-3, 4-6, 7-9, extras
        "phase_bins": [0, 3, 6, 9, 99],
        "phase_labels": ["Innings 1-3", "Innings 4-6", "Innings 7-9", "Extra innings"],
    },
    "nba": {
        "features": NBA_BASE_FEATURES,
        "game_col": "game_id",
        "phase_col": "period",
        "phase_bins": [0, 1, 2, 3, 4, 99],
        "phase_labels": ["Q1", "Q2", "Q3", "Q4", "Overtime"],
    },
}


def load_seasons(data_dir: Path, sport: str) -> pd.DataFrame:
    """Load every <season>_states.csv for a sport and tag rows with their season."""
    paths = sorted((data_dir / sport).glob("*_states.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No {sport.upper()} state CSVs in {data_dir / sport}. "
            f"Run the {sport} puller first (see ev_engine/README.md)."
        )
    frames = []
    for p in paths:
        m = re.match(r"(\d{4})_states\.csv", p.name)
        if not m:
            continue
        df = pd.read_csv(p)
        df["season"] = int(m.group(1))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["home_win"])
    if sport == "mlb":
        df = _add_mlb_derived(df)
    return df


def score(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
    }


def evaluate_sport(sport: str, data_dir: Path, test_season: int | None) -> dict:
    cfg = SPORTS[sport]
    feats = cfg["features"]
    df = load_seasons(data_dir, sport)

    seasons = sorted(df["season"].unique())
    if len(seasons) < 2:
        raise ValueError(f"Need at least two {sport.upper()} seasons to hold one out; found {seasons}.")
    test_season = test_season or seasons[-1]
    train = df[df["season"] != test_season]
    test = df[df["season"] == test_season]
    y_tr = train["home_win"].to_numpy(dtype=int)
    y_te = test["home_win"].to_numpy(dtype=int)

    # Baseline 1: always predict the home team's historical win rate.
    home_rate = y_tr.mean()
    p_base = np.full(len(test), home_rate)

    # Baseline 2: score difference only, ignoring how much game is left.
    diff_model = LogisticRegression(max_iter=1000)
    diff_model.fit(train[["score_diff"]], y_tr)
    p_diff = diff_model.predict_proba(test[["score_diff"]])[:, 1]

    # Full model: same pipeline and features as model_training.py.
    full = make_logreg_pipeline()
    full.fit(train[feats].to_numpy(dtype=np.float32), y_tr)
    p_full = full.predict_proba(test[feats].to_numpy(dtype=np.float32))[:, 1]

    results = {
        "sport": sport,
        "train_seasons": [int(s) for s in seasons if s != test_season],
        "test_season": int(test_season),
        "train_games": int(train[cfg["game_col"]].nunique()),
        "test_games": int(test[cfg["game_col"]].nunique()),
        "test_rows": int(len(test)),
        "models": {
            "home_win_rate_baseline": score(y_te, p_base),
            "score_diff_only_baseline": score(y_te, p_diff),
            "full_model": score(y_te, p_full),
        },
    }
    base_brier = results["models"]["home_win_rate_baseline"]["brier"]
    results["full_model_brier_skill"] = 1 - results["models"]["full_model"]["brier"] / base_brier

    # The leaky score: random row split, the way model_training.py reports it.
    X_all = df[feats].to_numpy(dtype=np.float32)
    y_all = df["home_win"].to_numpy(dtype=int)
    X_a, X_b, y_a, y_b = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)
    leaky = make_logreg_pipeline().fit(X_a, y_a)
    results["random_row_split_full_model"] = score(y_b, leaky.predict_proba(X_b)[:, 1])

    # How good is the full model at each stage of the game?
    phase = pd.cut(test[cfg["phase_col"]], bins=cfg["phase_bins"], labels=cfg["phase_labels"])
    by_phase = {}
    for label in cfg["phase_labels"]:
        mask = (phase == label).to_numpy()
        if mask.sum() >= 50:
            by_phase[label] = {"rows": int(mask.sum()), **score(y_te[mask], p_full[mask])}
    results["full_model_by_phase"] = by_phase

    # Calibration: when the model says 70%, does the home team win about 70% of the time?
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p_full, edges) - 1, 0, 9)
    calib = []
    for b in range(10):
        mask = idx == b
        if mask.sum() >= 30:
            calib.append({
                "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                "predicted": float(p_full[mask].mean()),
                "actual": float(y_te[mask].mean()),
                "rows": int(mask.sum()),
            })
    results["calibration"] = calib

    plot_calibration(sport, test_season, calib)
    return results


def plot_calibration(sport: str, season: int, calib: list[dict]) -> Path:
    out = REPO / "charts" / f"{sport}_calibration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1, label="Perfectly calibrated")
    if calib:
        ax.plot(
            [c["predicted"] for c in calib], [c["actual"] for c in calib],
            marker="o", color="#2563eb", linewidth=2, label="Full model",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted home win probability")
    ax.set_ylabel("Actual home win rate")
    ax.set_title(f"{sport.upper()} win probability calibration\n(held-out {season} season)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def print_summary(r: dict) -> None:
    print(f"\n{r['sport'].upper()}: trained on {r['train_seasons']} ({r['train_games']:,} games), "
          f"tested on {r['test_season']} ({r['test_games']:,} games, {r['test_rows']:,} game states)\n")
    print("| Model | Brier (lower is better) | Log loss | Accuracy |")
    print("|---|---|---|---|")
    names = {
        "home_win_rate_baseline": "Home win rate only",
        "score_diff_only_baseline": "Score difference only",
        "full_model": "Full model",
    }
    for key, label in names.items():
        m = r["models"][key]
        print(f"| {label} | {m['brier']:.4f} | {m['log_loss']:.4f} | {m['accuracy']:.1%} |")
    leak = r["random_row_split_full_model"]
    print(f"| Full model, random row split (leaky) | {leak['brier']:.4f} | {leak['log_loss']:.4f} | {leak['accuracy']:.1%} |")
    print(f"\nBrier skill vs. home win rate: {r['full_model_brier_skill']:.1%}")
    print("\n| Game phase | Rows | Brier | Accuracy |")
    print("|---|---|---|---|")
    for label, m in r["full_model_by_phase"].items():
        print(f"| {label} | {m['rows']:,} | {m['brier']:.4f} | {m['accuracy']:.1%} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sport", choices=["mlb", "nba", "both"], default="both")
    parser.add_argument("--test-season", type=int, default=None,
                        help="Season to hold out (default: the latest available)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    sports = ["mlb", "nba"] if args.sport == "both" else [args.sport]
    out_dir = REPO / "results"
    out_dir.mkdir(exist_ok=True)
    for sport in sports:
        try:
            r = evaluate_sport(sport, args.data_dir, args.test_season)
        except (FileNotFoundError, ValueError) as e:
            print(f"Skipping {sport.upper()}: {e}")
            continue
        (out_dir / f"{sport}_metrics.json").write_text(json.dumps(r, indent=2))
        print_summary(r)


if __name__ == "__main__":
    main()
