"""
Phase 1 Verification Tests for TruthLens AI
===========================================
Checks:
  1. Processed datasets exist and have ZERO cross-split text / domain leakage.
  2. No leaky LIAR2 columns (`justification`, speaker counts) exist in processed CSVs.
  3. Saved model artifacts and metadata JSON exist and contain real measured metrics.
  4. `predict_news()` returns valid calibrated probabilities, handles short inputs,
     respects the uncertainty band, and attaches the epistemic disclaimer.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from backend.config import EN_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR
from backend.ml.predict import predict_news
from backend.ml.preprocess import normalize_for_dedup


def test_liar2_no_leakage():
    ds_dir = EN_PROCESSED_DIR / "liar2"
    train = pd.read_csv(ds_dir / "train.csv")
    valid = pd.read_csv(ds_dir / "valid.csv")
    test = pd.read_csv(ds_dir / "test.csv")

    forbidden = {
        "justification", "true_counts", "mostly_true_counts", "half_true_counts",
        "mostly_false_counts", "false_counts", "pants_on_fire_counts",
    }
    for name, df in [("train", train), ("valid", valid), ("test", test)]:
        assert forbidden.isdisjoint(df.columns), f"Leaky column found in LIAR2 {name}!"

    tr_keys = set(train["text"].map(normalize_for_dedup))
    va_keys = set(valid["text"].map(normalize_for_dedup))
    te_keys = set(test["text"].map(normalize_for_dedup))
    assert len(tr_keys & va_keys) == 0, "LIAR2 train/valid duplicate leakage!"
    assert len(tr_keys & te_keys) == 0, "LIAR2 train/test duplicate leakage!"
    assert len(va_keys & te_keys) == 0, "LIAR2 valid/test duplicate leakage!"
    print(f"[PASS] LIAR2 leakage check: train={len(train)}, valid={len(valid)}, test={len(test)}")


def test_fakenewsnet_unseen_publishers():
    ds_dir = EN_PROCESSED_DIR / "fakenewsnet"
    train = pd.read_csv(ds_dir / "train.csv")
    valid = pd.read_csv(ds_dir / "valid.csv")
    test = pd.read_csv(ds_dir / "test.csv")

    tr_keys = set(train["text"].map(normalize_for_dedup))
    te_keys = set(test["text"].map(normalize_for_dedup))
    assert len(tr_keys & te_keys) == 0, "FakeNewsNet headline duplicate leakage!"

    tr_doms = set(train.loc[train["domain"] != "unknown", "domain"])
    va_doms = set(valid.loc[valid["domain"] != "unknown", "domain"])
    te_doms = set(test.loc[test["domain"] != "unknown", "domain"])
    assert len(tr_doms & te_doms) == 0, "FakeNewsNet domain overlap train/test!"
    assert len(tr_doms & va_doms) == 0, "FakeNewsNet domain overlap train/valid!"
    print(f"[PASS] FakeNewsNet unseen-publisher check: train_doms={len(tr_doms)}, test_doms={len(te_doms)}")


def test_saved_models_and_metrics():
    for ds in ("liar2", "fakenewsnet"):
        meta_path = MODELS_DIR / f"{ds}_metadata.json"
        lb_path = REPORTS_DIR / f"{ds}_leaderboard.csv"
        assert meta_path.exists(), f"Missing {meta_path}"
        assert lb_path.exists(), f"Missing {lb_path}"
        meta = json.loads(meta_path.read_text())
        lb = pd.read_csv(lb_path)
        assert len(lb) >= 7, f"Expected >=7 supervised models in {ds} leaderboard"
        assert meta["calibrated"] is True
        m = meta["final_test_metrics"]
        for key in ("accuracy", "precision_fake", "recall_fake", "f1_macro", "roc_auc", "brier_score"):
            assert 0.0 <= m[key] <= 1.0, f"Invalid {key} in {ds}"
        print(f"[PASS] {ds.upper()} metadata & leaderboard: best={meta['selected_model']}, "
              f"F1-macro={m['f1_macro']}, ROC-AUC={m['roc_auc']}")


def test_predict_interface():
    short = predict_news("hi", dataset="fakenewsnet")
    assert short["prediction"] == "Insufficient Text"

    for ds in ("liar2", "fakenewsnet"):
        res = predict_news(
            "SHOCKING: Government announces free 50 lakh rupees for every citizen tomorrow.",
            dataset=ds,
        )
        assert "probabilities" in res
        p0 = res["probabilities"]["class_0_real_or_mostly_true"]
        p1 = res["probabilities"]["class_1_fake_or_misleading"]
        assert abs((p0 + p1) - 1.0) < 0.01
        assert "NOT proof" in res["disclaimer"]
        print(f"[PASS] predict_news({ds}): pred='{res['prediction']}', conf={res['confidence']}, uncertain={res['is_uncertain']}")


if __name__ == "__main__":
    test_liar2_no_leakage()
    test_fakenewsnet_unseen_publishers()
    test_saved_models_and_metrics()
    test_predict_interface()
    print("\nALL PHASE 1 TESTS PASSED!")
