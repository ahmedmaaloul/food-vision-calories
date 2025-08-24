import pandas as pd
from pathlib import Path

class CalorieTable:
    def __init__(self, path: str = "data/calories_map.csv"):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Calories map not found: {path}")
        df = pd.read_csv(path)
        df["class"] = df["class"].str.strip().str.lower()
        self.map = dict(zip(df["class"], df["avg_calories"]))
    def get(self,label: str) -> int:
        """Return average calories for a given food class."""
        return int(self.map.get(label.strip().lower(),300))