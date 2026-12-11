"""Business logic: review fetching and ML-based trust scoring.

Kept separate from app.py so routes stay thin and this module can be
unit-tested without starting Flask.
"""
import logging
import os
import pickle
import random
import re
from pathlib import Path
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

SERPAPI_URL = "https://serpapi.com/search"
ASIN_RE = re.compile(r"(?:/dp/|/gp/product/|/product-reviews/|/)([A-Z0-9]{10})(?:[/?#]|$)")
FAKE_LABELS = {"fake", "cg", "0", "false", "spam"}   # class names treated as "fake"

DEMO_REVIEWS = [
    "Amazing product", "Worst product", "Very good quality",
    "Fake product", "Highly recommended", "Waste of money",
]


# ---------------- Text & URL helpers ----------------
def clean_text(text: str) -> str:
    """Same preprocessing is used in train_model.py and at prediction time."""
    return re.sub(r"[^a-z\s]", "", (text or "").lower())


def extract_asin(url: str):
    match = ASIN_RE.search(urlparse(url).path + "/")
    return match.group(1) if match else None


def amazon_domain(url: str) -> str:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    return host if host.startswith("amazon.") else "amazon.com"


# ---------------- Review sources ----------------
def fetch_amazon_reviews(url: str, api_key: str, limit: int = 10) -> list[str]:
    """Fetch reviews for an Amazon product via SerpAPI.

    Uses the documented `amazon_product` engine (needs `asin`). Review field
    names are read defensively; verify them against a live response in the
    SerpAPI playground for your plan/region.
    """
    asin = extract_asin(url)
    if not asin or not api_key:
        return []
    params = {"engine": "amazon_product", "asin": asin,
              "amazon_domain": amazon_domain(url), "api_key": api_key}
    try:
        resp = requests.get(SERPAPI_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        log.warning("SerpAPI request failed: %s", exc)
        return []

    info = data.get("reviews_information") or {}
    raw = []
    for key in ("authors_reviews", "other_countries_reviews"):
        raw.extend(info.get(key) or [])
    texts = [(r.get("text") or r.get("body") or "").strip() for r in raw if isinstance(r, dict)]
    return [t for t in texts if t][:limit]


def parse_pasted_reviews(text: str, limit: int = 50) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()][:limit]


def demo_reviews() -> list[str]:
    return random.sample(DEMO_REVIEWS, 5)


# ---------------- ML analyzer ----------------
class ReviewAnalyzer:
    """Wraps the pickled sklearn model + vectorizer."""

    def __init__(self, model_path: str, vectorizer_path: str):
        self.model = self.vectorizer = None
        self.error = ""
        missing = [p for p in (model_path, vectorizer_path) if not os.path.isfile(p)]
        if missing:
            self.error = "Model file(s) not found: " + ", ".join(missing)
            log.error(self.error)
            return
        try:
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            with open(vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            classes = [str(c).lower() for c in self.model.classes_]
            self.fake_idx = next((i for i, c in enumerate(classes) if c in FAKE_LABELS), 0)
            log.info("Model loaded. classes=%s fake_idx=%s", classes, self.fake_idx)
        except Exception as exc:   # corrupt file, scikit-learn version mismatch, wrong object type...
            self.error = (f"Model files exist but could not be loaded ({type(exc).__name__}: {exc}). "
                          "Re-run train_model.py with the same Python environment you use for the app.")
            log.error(self.error)
            self.model = self.vectorizer = None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def explain(self, text: str, top: int = 8):
        """Exact per-word contributions for a linear model (coef x tf-idf value)."""
        if not self.ready or not hasattr(self.model, "coef_"):
            return None
        X = self.vectorizer.transform([clean_text(text)]).tocoo()
        names = self.vectorizer.get_feature_names_out()
        coef = self.model.coef_[0]                       # positive -> classes_[1]
        sign = 1 if self.fake_idx == 1 else -1           # make positive = pushes toward FAKE
        contribs = {names[j]: float(sign * coef[j] * v) for j, v in zip(X.col, X.data)}
        ranked = sorted(contribs.items(), key=lambda t: -abs(t[1]))[:top]
        peak = max((abs(v) for _, v in ranked), default=1) or 1
        rows = [{"word": w, "value": round(v, 3), "pct": round(abs(v) / peak * 100),
                 "dir": "fake" if v > 0 else "real"} for w, v in ranked]
        segments = []
        for tok in re.findall(r"\w+|\W+", text):
            v = contribs.get(clean_text(tok)) if tok.strip() and tok[0].isalnum() else None
            segments.append({"t": tok, "cls": ("" if not v else "fake" if v > 0 else "real"),
                             "tip": f"{v:+.3f}" if v else ""})
        return {"rows": rows, "segments": segments}

    def analyze(self, reviews: list[str], source: str) -> dict:
        vectors = self.vectorizer.transform([clean_text(r) for r in reviews])
        probas = self.model.predict_proba(vectors)
        items = []
        for text, p in zip(reviews, probas):
            fake = float(p[self.fake_idx]) * 100
            real = 100 - fake
            flags = [f"Model estimates {fake:.0f}% chance this review is fake"] if fake > 50 else []
            items.append({"text": text, "score": round(real), "flags": flags,
                          "sentiment": analyze_sentiment(text)["label"]})

        overall = round(sum(i["score"] for i in items) / len(items))
        if overall >= 70:
            verdict, level, icon = "Looks Genuine", "ok", "fa-circle-check"
        elif overall >= 45:
            verdict, level, icon = "Proceed With Caution", "warn", "fa-triangle-exclamation"
        else:
            verdict, level, icon = "High Risk", "bad", "fa-circle-xmark"
        return {"score": overall, "verdict": verdict, "level": level, "icon": icon,
                "total": len(items), "flagged": sum(1 for i in items if i["flags"]),
                "items": items, "source": source}


# ---------------- Sentiment analysis (positive / negative / neutral) ----------------
try:  # preferred: VADER (pip install vaderSentiment)
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except ImportError:
    _VADER = None

_POS = {"good": 1.9, "great": 3.1, "amazing": 2.8, "excellent": 3.2, "love": 3.2, "loved": 2.9,
        "best": 3.2, "awesome": 3.1, "perfect": 2.7, "nice": 1.8, "happy": 2.7, "recommend": 1.5,
        "recommended": 1.5, "quality": 1.0, "worth": 1.2, "fast": 1.2, "comfortable": 1.9,
        "satisfied": 2.0, "wonderful": 2.7, "fantastic": 2.6, "superb": 2.9}
_NEG = {"bad": -2.5, "worst": -3.1, "terrible": -2.1, "awful": -2.0, "hate": -2.7, "waste": -1.8,
        "poor": -2.1, "broken": -2.0, "fake": -2.1, "disappointed": -2.0, "useless": -2.3,
        "slow": -1.0, "cheap": -1.0, "defective": -2.2, "refund": -1.0, "damaged": -1.9,
        "horrible": -2.5, "return": -0.8, "scam": -2.8, "late": -1.1}
_LEX = {**_POS, **_NEG}
_NEGATORS = {"not", "no", "never", "dont", "don't", "isnt", "isn't", "wasnt", "wasn't", "cant", "can't", "didnt", "didn't"}
_BOOST = {"very": 0.3, "really": 0.3, "extremely": 0.4, "so": 0.2, "totally": 0.3, "highly": 0.3}


def analyze_sentiment(text: str) -> dict:
    """Return label (positive/negative/neutral), VADER-style compound in [-1,1] and word evidence."""
    tokens = re.findall(r"[a-z']+", (text or "").lower())
    lex = _VADER.lexicon if _VADER else _LEX
    words, total = [], 0.0
    for i, tok in enumerate(tokens):
        val = lex.get(tok)
        if not val:
            continue
        window = tokens[max(0, i - 3):i]
        val *= 1 + sum(_BOOST.get(w, 0) for w in window)
        if any(w in _NEGATORS for w in window):
            val *= -0.74
        words.append({"word": tok, "value": round(val, 2)})
        total += val
    if _VADER:
        sc = _VADER.polarity_scores(text or "")
        compound, pos, neg, neu = sc["compound"], sc["pos"], sc["neg"], sc["neu"]
    else:
        compound = total / ((total * total + 15) ** 0.5) if total else 0.0
        p = sum(w["value"] for w in words if w["value"] > 0)
        n = -sum(w["value"] for w in words if w["value"] < 0)
        den = p + n + 1
        pos, neg = p / den, n / den
        neu = max(0.0, 1 - pos - neg)
    label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
    return {"label": label, "compound": round(compound, 3), "engine": "VADER" if _VADER else "built-in lexicon",
            "pos": round(pos * 100), "neg": round(neg * 100), "neu": round(neu * 100),
            "words": sorted(words, key=lambda w: -abs(w["value"]))[:12]}
