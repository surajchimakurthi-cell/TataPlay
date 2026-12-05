tata-play-retention-copilot/
├── README.md
├── .env.example
├── .gitignore
├── pyproject.toml # or requirements.txt
├── data/
│   ├── raw/ # Untouched exports (subscribers.csv, recharges.csv)
│   ├── interim/ # Audit logs & deduplication reports
│   ├── processed/ # SQLite/DuckDB database & feature tables
│   └── policies/ # Tata Play retention, billing & support policy docs
├── src/
│   ├── part_a_data/
│   │   ├── ingest.py
│   │   ├── clean_subscribers.py
│   │   ├── clean_recharges.py
│   │   └── load_db.py
│   ├── part_b_churn/
│   │   ├── features.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── threshold.py
│   ├── part_c_segments_revenue/
│   │   ├── segments.py
│   │   ├── revenue_model.py
│   │   └── risk_ranker.py
│   ├── part_d_copilot/
│   │   ├── classifier.py
│   │   ├── extractor.py
│   │   ├── policy_rag.py
│   │   └── brief_writer.py
│   └── shared/
│       ├── db.py
│       ├── schemas.py
│       └── checkpoints.py
├── tests/
│   ├── test_part_a.py
│   ├── test_part_b.py
│   ├── test_part_c.py
│   └── test_part_d.py
└── notebooks/ # Optional exploratory checks (keep production code in src/)
