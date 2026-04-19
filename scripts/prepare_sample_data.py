import pandas as pd
from pathlib import Path

sample = [
    ("Our side is always right and the enemy is pure evil.", 1),
    ("The quarterly report shows a 4 percent increase in sales.", 0),
    ("Only fools would disagree with this obvious truth.", 1),
    ("The weather forecast predicts rain in the afternoon.", 0),
    ("They are trying to destroy everything you care about.", 1),
    ("The meeting starts at 10 AM in room 204.", 0),
]

out_path = Path("data/propaganda_data.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(sample, columns=["text", "label"]).to_csv(out_path, index=False)
print(f"Sample data written to {out_path}")
