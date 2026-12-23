
from typing import Dict, List, Optional
import math
import pandas as pd


def sector_zscore(raw: Dict[str, float], sector_map: Dict[str, str]) -> Dict[str, float]:
    if not raw:
        return {}

    df = pd.DataFrame(
        [{"ticker": t, "raw": v, "sector": sector_map.get(t, "Unknown")} for t, v in raw.items()]
    )

    # Exclude non-finite values before calculating sector statistics.
    df = df[df["raw"].map(math.isfinite)]

    def _zscore_group(group: pd.Series) -> pd.Series:
        std = group.std(ddof=1)
        if pd.isna(std) or len(group) < 2:
            return pd.Series([None] * len(group), index=group.index)
        if std == 0:
            return pd.Series([0.0] * len(group), index=group.index)
        return (group - group.mean()) / std

    df["z"] = df.groupby("sector")["raw"].transform(_zscore_group)

    return {row["ticker"]: row["z"] for _, row in df.iterrows() if pd.notna(row["z"])}
