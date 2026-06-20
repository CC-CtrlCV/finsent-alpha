from __future__ import annotations

from dataclasses import dataclass
import math
import re

import pandas as pd


POSITIVE_TERMS = {
    "beat",
    "beats",
    "boost",
    "bullish",
    "growth",
    "higher",
    "improve",
    "improves",
    "launch",
    "outperform",
    "profit",
    "raise",
    "raises",
    "record",
    "recover",
    "upgrade",
    "upside",
    "strong",
    "surge",
    "wins",
}

NEGATIVE_TERMS = {
    "bearish",
    "cut",
    "cuts",
    "decline",
    "downgrade",
    "falls",
    "fraud",
    "lawsuit",
    "loss",
    "miss",
    "misses",
    "probe",
    "recall",
    "risk",
    "slows",
    "weak",
    "warning",
    "worse",
    "slump",
    "pressure",
}


@dataclass
class SentimentScorer:
    mode: str = "auto"
    model_name: str = "ProsusAI/finbert"
    local_files_only: bool = False
    device: int = -1

    def __post_init__(self) -> None:
        self._pipeline = None
        self.active_mode = "lexicon"
        if self.mode not in {"auto", "finbert", "lexicon"}:
            raise ValueError("mode must be one of: auto, finbert, lexicon")
        if self.mode in {"auto", "finbert"}:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
                self._pipeline = pipeline(
                    "text-classification",
                    model=model,
                    tokenizer=tokenizer,
                    top_k=None,
                    device=self.device,
                )
                self.active_mode = "finbert"
            except Exception as exc:
                if self.mode == "finbert":
                    raise RuntimeError(
                        "FinBERT could not be loaded. Install transformers/torch and ensure "
                        "ProsusAI/finbert is available locally or via network."
                    ) from exc
                self.active_mode = "lexicon"

    def score_texts(self, texts: list[str], batch_size: int = 16) -> pd.DataFrame:
        if self.active_mode == "finbert" and self._pipeline is not None:
            return self._score_finbert(texts, batch_size=batch_size)
        return self._score_lexicon(texts)

    def score_news(self, news: pd.DataFrame, text_col: str = "clean_title") -> pd.DataFrame:
        scored = self.score_texts(news[text_col].fillna("").astype(str).tolist())
        return pd.concat([news.reset_index(drop=True), scored], axis=1)

    def _score_finbert(self, texts: list[str], batch_size: int) -> pd.DataFrame:
        if not texts:
            return _empty_score_frame()
        outputs = self._pipeline(texts, batch_size=batch_size, truncation=True)
        rows = []
        for output in outputs:
            scores = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
            for item in output:
                label = str(item["label"]).lower()
                if "positive" in label:
                    scores["positive"] = float(item["score"])
                elif "negative" in label:
                    scores["negative"] = float(item["score"])
                elif "neutral" in label:
                    scores["neutral"] = float(item["score"])
            label = max(scores, key=scores.get)
            rows.append(
                {
                    "positive_prob": scores["positive"],
                    "negative_prob": scores["negative"],
                    "neutral_prob": scores["neutral"],
                    "sentiment_label": label,
                    "sentiment_score": scores["positive"] - scores["negative"],
                    "sentiment_model": "ProsusAI/finbert",
                }
            )
        return pd.DataFrame(rows)

    def _score_lexicon(self, texts: list[str]) -> pd.DataFrame:
        if not texts:
            return _empty_score_frame()
        rows = []
        for text in texts:
            tokens = re.findall(r"[a-zA-Z]+", text.lower())
            positive_hits = sum(token in POSITIVE_TERMS for token in tokens)
            negative_hits = sum(token in NEGATIVE_TERMS for token in tokens)
            total_hits = positive_hits + negative_hits

            if total_hits == 0:
                positive_prob, negative_prob, neutral_prob = 0.10, 0.10, 0.80
            else:
                raw = (positive_hits - negative_hits) / total_hits
                confidence = min(0.90, 0.45 + 0.12 * total_hits)
                neutral_prob = max(0.05, 0.35 - 0.05 * total_hits)
                remaining = 1.0 - neutral_prob
                tilt = 1.0 / (1.0 + math.exp(-3.0 * raw))
                positive_prob = remaining * tilt
                negative_prob = remaining * (1.0 - tilt)
                if raw > 0:
                    positive_prob = max(positive_prob, confidence)
                elif raw < 0:
                    negative_prob = max(negative_prob, confidence)
                total = positive_prob + negative_prob + neutral_prob
                positive_prob /= total
                negative_prob /= total
                neutral_prob /= total

            scores = {
                "positive": positive_prob,
                "negative": negative_prob,
                "neutral": neutral_prob,
            }
            label = max(scores, key=scores.get)
            rows.append(
                {
                    "positive_prob": positive_prob,
                    "negative_prob": negative_prob,
                    "neutral_prob": neutral_prob,
                    "sentiment_label": label,
                    "sentiment_score": positive_prob - negative_prob,
                    "sentiment_model": "financial_lexicon_fallback",
                }
            )
        return pd.DataFrame(rows)


def _empty_score_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "positive_prob",
            "negative_prob",
            "neutral_prob",
            "sentiment_label",
            "sentiment_score",
            "sentiment_model",
        ]
    )
