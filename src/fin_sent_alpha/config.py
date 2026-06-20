from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class ProjectConfig:
    project_name: str
    start_date: str
    end_date: str
    market_ticker: str
    target_horizons: tuple[int, ...]
    market_close_hour_utc: int
    transaction_cost_bps: float
    top_quantile: float
    random_seed: int
    raw_dir: Path
    processed_dir: Path
    feature_dir: Path
    report_dir: Path
    figure_dir: Path

    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectConfig":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        root = path.parent.parent
        return cls(
            project_name=payload["project_name"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
            market_ticker=payload["market_ticker"],
            target_horizons=tuple(int(x) for x in payload["target_horizons"]),
            market_close_hour_utc=int(payload["market_close_hour_utc"]),
            transaction_cost_bps=float(payload["transaction_cost_bps"]),
            top_quantile=float(payload["top_quantile"]),
            random_seed=int(payload["random_seed"]),
            raw_dir=root / payload["raw_dir"],
            processed_dir=root / payload["processed_dir"],
            feature_dir=root / payload["feature_dir"],
            report_dir=root / payload["report_dir"],
            figure_dir=root / payload["figure_dir"],
        )

    def ensure_dirs(self) -> None:
        for path in [
            self.raw_dir,
            self.processed_dir,
            self.feature_dir,
            self.report_dir,
            self.figure_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path = "config/default_config.json") -> ProjectConfig:
    return ProjectConfig.from_json(path)

