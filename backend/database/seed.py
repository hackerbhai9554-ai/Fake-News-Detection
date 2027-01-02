"""
TruthLens AI — Phase 5: Seed Real Measured ML Metrics into Database
===================================================================
Reads actual Phase 1–3 CSV leaderboards from `reports/` and upserts them into
`model_performance`. NEVER inserts fabricated or hardcoded accuracy numbers.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT
from backend.database.models import ModelPerformance

_LEADERBOARDS = [
    ("liar2", PROJECT_ROOT / "reports" / "phase1" / "liar2_leaderboard.csv"),
    ("fakenewsnet", PROJECT_ROOT / "reports" / "phase1" / "fakenewsnet_leaderboard.csv"),
    ("hindi_full", PROJECT_ROOT / "reports" / "phase3" / "hindi_full_leaderboard.csv"),
]


def seed_model_performance(db: Session) -> int:
    count = 0
    for dataset_key, csv_path in _LEADERBOARDS:
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            m_name = str(row["model"])
            existing = (
                db.query(ModelPerformance)
                .filter_by(dataset=dataset_key, model_name=m_name)
                .first()
            )
            values = dict(
                accuracy=float(row["test_accuracy"]),
                precision=float(row["test_precision_fake"]),
                recall=float(row["test_recall_fake"]),
                f1_score=float(row["test_f1_macro"]),
                roc_auc=float(row["test_roc_auc"]),
                brier_score=float(row["test_brier"]),
            )
            if existing:
                for k, v in values.items():
                    setattr(existing, k, v)
            else:
                db.add(ModelPerformance(dataset=dataset_key, model_name=m_name, **values))
            count += 1
    db.commit()
    return count
