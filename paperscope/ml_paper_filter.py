#!/usr/bin/env python3
"""
ML Paper Filter for Trading Strategies Pipeline

Scans paper analyses for machine learning methods applicable to
the trading_strategies/lib/ S1-S5 pipeline stages, scores relevance,
and generates a dedicated HTML report grouped by stage.

Usage:
    # Full scan of all 60k analyses (parallel, ~2-3 min)
    python3 research_papers/ml_paper_filter.py

    # With pre-computed V2 scores (adds V2 tier/score overlay)
    python3 research_papers/ml_paper_filter.py \
        --scores outputs/paper_scores_v2.json

    # Limit for testing
    python3 research_papers/ml_paper_filter.py --limit 1000
"""
import json
import multiprocessing as mp

import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

sys.path.insert(0, str(Path(__file__).parent.parent))

# ──────────────────────────────────────────────────────────────────────
# ML METHOD TAXONOMY
# ──────────────────────────────────────────────────────────────────────

ML_METHODS: Dict[str, List[str]] = {
    # Supervised — classical
    "XGBoost / Gradient Boosting": [
        "xgboost", "lightgbm", "catboost", "gradient boost",
        "gradient-boost", "gbdt", "gbm",
    ],
    "Random Forest / Bagging": [
        "random forest", "bagging", "extra trees", "decision tree ensemble",
    ],
    "Support Vector Machine": [
        "support vector", "svm", "svc", "svr",
    ],
    "Linear / Regularised": [
        "lasso", "ridge regression", "elastic net", "logistic regression",
        "penalized regression", "regularized regression", "regularised regression",
    ],
    # Supervised — deep learning
    "LSTM / GRU / RNN": [
        "lstm", "long short-term memory", "gru", "gated recurrent",
        "recurrent neural", "rnn",
    ],
    "Transformer / Attention": [
        "transformer", "attention mechanism", "self-attention",
        "multi-head attention", "bert", "gpt",
    ],
    "CNN / Convolutional": [
        "convolutional neural", "cnn", "1d-cnn", "temporal convolution",
        "tcn", "wavenet",
    ],
    "Neural Network (general)": [
        "neural network", "deep learning", "feedforward network",
        "multilayer perceptron", "mlp", "deep neural",
    ],
    "Autoencoder / Generative": [
        "autoencoder", "variational autoencoder", "vae",
        "generative adversarial", "gan", "diffusion model",
    ],
    # Reinforcement learning
    "Reinforcement Learning": [
        "reinforcement learning", "q-learning", "deep q",
        "policy gradient", "actor-critic", "ppo", "dqn",
        "reward shaping", "markov decision",
    ],
    # Unsupervised / clustering
    "Clustering / Regime Detection": [
        "k-means", "kmeans", "gaussian mixture", "gmm",
        "hidden markov", "hmm", "regime detection", "regime switch",
        "spectral clustering", "dbscan",
    ],
    # Feature / model selection
    "Feature Engineering / Selection": [
        "feature importance", "feature selection", "shap",
        "permutation importance", "mutual information",
        "principal component", "pca", "factor model",
    ],
    # Meta-labeling / advanced ML methodology
    "Meta-Labeling / Triple Barrier": [
        "meta-labeling", "meta labeling", "triple barrier",
        "sample weight", "fractional differentiation",
        "frac-diff", "fracdiff",
    ],
    # Bayesian / probabilistic
    "Bayesian Methods": [
        "bayesian optimization", "bayesian inference",
        "gaussian process", "mcmc", "variational inference",
        "bayesian neural", "uncertainty quantification",
    ],
    # Ensemble / stacking
    "Ensemble / Stacking": [
        "ensemble method", "model stacking", "blending",
        "boosted ensemble", "voting classifier", "model averaging",
    ],
    # NLP for finance
    "NLP / Sentiment": [
        "sentiment analysis", "natural language processing",
        "text mining", "news sentiment", "nlp",
        "word embedding", "text classification",
    ],
    # Online / adaptive
    "Online / Adaptive Learning": [
        "online learning", "adaptive learning", "concept drift",
        "incremental learning", "transfer learning", "domain adaptation",
    ],
}

# ──────────────────────────────────────────────────────────────────────
# S1-S5 STAGE KEYWORD MAPPING
# ──────────────────────────────────────────────────────────────────────

STAGE_KEYWORDS: Dict[str, Dict[str, List[str]]] = {
    "S1 Screening": {
        "description": "Universe selection, pair filtering, stationarity tests",
        "keywords": [
            "cointegration", "stationarity", "unit root", "adf test",
            "augmented dickey", "hurst exponent", "half-life", "halflife",
            "mean-reverting", "mean reverting", "pair selection",
            "universe selection", "asset screening", "stock screening",
            "filter", "pre-screen", "efficiency ratio",
        ],
    },
    "S2 Signal Generation": {
        "description": "Entry/exit signals, alpha factors, predictive models",
        "keywords": [
            "signal generation", "trading signal", "entry signal",
            "exit signal", "alpha factor", "alpha generation",
            "return prediction", "price prediction", "forecast",
            "z-score", "zscore", "kalman filter", "bollinger",
            "moving average", "rsi", "momentum signal",
            "mean reversion", "trend following", "pairs trading",
            "statistical arbitrage", "stat arb", "spread trading",
            "cross-sectional momentum", "time series momentum",
            "factor investing", "smart beta",
        ],
    },
    "S2 Optimization": {
        "description": "Hyperparameter tuning, parameter optimization",
        "keywords": [
            "hyperparameter", "parameter optimization", "grid search",
            "bayesian optimization", "optuna", "parameter tuning",
            "cross-validation", "model selection", "parameter sensitivity",
            "walk-forward optimization", "genetic algorithm",
            "evolutionary optimization", "particle swarm",
        ],
    },
    "S3 Validation": {
        "description": "Walk-forward, CV, overfitting detection, out-of-sample",
        "keywords": [
            "walk-forward", "walk forward", "expanding window",
            "rolling window", "cross-validation", "purged",
            "embargo", "combinatorial", "cpcv",
            "out-of-sample", "out of sample", "oos",
            "in-sample", "overfitting", "overfit",
            "data snooping", "backtest", "backtesting",
            "model validation", "generalization",
            "train-test split", "temporal split",
        ],
    },
    "S4 Significance": {
        "description": "Statistical tests, multiple testing, deflated Sharpe",
        "keywords": [
            "deflated sharpe", "probabilistic sharpe",
            "multiple testing", "false discovery", "fdr",
            "multiple comparison", "bonferroni", "holm",
            "permutation test", "bootstrap", "monte carlo",
            "statistical significance", "p-value", "p-hacking",
            "survivorship bias", "selection bias",
            "white reality check", "stepwise spa",
            "sharpe ratio test", "hypothesis test",
        ],
    },
    "S5 Portfolio Construction": {
        "description": "Portfolio optimization, allocation, risk management",
        "keywords": [
            "portfolio optimization", "portfolio construction",
            "risk parity", "equal risk", "hierarchical risk",
            "hrp", "black-litterman", "mean-variance",
            "kelly criterion", "position sizing", "bet sizing",
            "allocation", "diversification", "rebalancing",
            "transaction cost", "turnover", "execution",
            "risk management", "drawdown control",
            "volatility targeting", "vol targeting",
            "covariance estimation", "correlation",
        ],
    },
}

# Keywords that indicate the paper is about ML applied to trading
# (not just ML theory or non-financial ML)
TRADING_CONTEXT_KEYWORDS: List[str] = [
    "trading", "financial market", "stock market", "equity",
    "portfolio", "asset", "return", "alpha", "sharpe",
    "hedge fund", "investment", "backtest", "strategy",
    "pairs", "spread", "arbitrage", "momentum", "mean reversion",
    "price", "volatility", "risk", "drawdown", "profit",
    "execution", "order", "market making",
    "etf", "futures", "options", "forex", "fx",
]


# ──────────────────────────────────────────────────────────────────────
# ANALYSIS SCANNER
# ──────────────────────────────────────────────────────────────────────


def _extract_text(obj) -> str:
    """Recursively extract text from nested JSON structures."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, (int, float, bool)):
        return str(obj)
    if isinstance(obj, dict):
        return " ".join(_extract_text(v) for v in obj.values())
    if isinstance(obj, list):
        return " ".join(_extract_text(item) for item in obj)
    return str(obj)


def _match_keywords(text: str, keywords: List[str]) -> Set[str]:
    """Return set of matched keywords from text (case-insensitive)."""
    matched = set()
    for kw in keywords:
        if kw in text:
            matched.add(kw)
    return matched


def scan_paper(json_path: Path) -> Optional[Dict]:
    """Scan a single analysis JSON for ML + trading stage relevance.

    Returns a result dict if the paper has ML content in a trading context,
    else None.
    """
    try:
        with open(json_path, "r") as f:
            analysis = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    paper_id = analysis.get("arxiv_id", "unknown")
    title = _extract_text(analysis.get("title", ""))

    # Build full text for keyword matching
    text_fields = [
        title,
        _extract_text(analysis.get("main_contribution", "")),
        _extract_text(analysis.get("methodology", "")),
        _extract_text(analysis.get("key_findings", [])),
        _extract_text(analysis.get("trading_applications", [])),
        _extract_text(analysis.get("actionable_insights", [])),
        _extract_text(analysis.get("hyperparameters", [])),
        _extract_text(analysis.get("builds_on", [])),
    ]
    full_text = " ".join(text_fields).lower()

    # ── Step 1: Must have ML content ──
    matched_ml_methods: Dict[str, Set[str]] = {}
    for method_name, keywords in ML_METHODS.items():
        hits = _match_keywords(full_text, keywords)
        if hits:
            matched_ml_methods[method_name] = hits

    if not matched_ml_methods:
        return None  # Not an ML paper

    # ── Step 2: Must have trading context ──
    trading_hits = _match_keywords(full_text, TRADING_CONTEXT_KEYWORDS)
    if len(trading_hits) < 2:
        return None  # Not trading-related enough

    # ── Step 3: Map to pipeline stages ──
    matched_stages: Dict[str, Set[str]] = {}
    for stage_name, stage_info in STAGE_KEYWORDS.items():
        hits = _match_keywords(full_text, stage_info["keywords"])
        if hits:
            matched_stages[stage_name] = hits

    # ── Step 4: Score relevance ──
    # ML depth (more methods matched = deeper ML paper)
    ml_depth = sum(len(v) for v in matched_ml_methods.values())
    # Stage breadth (papers covering multiple stages more valuable)
    stage_breadth = sum(len(v) for v in matched_stages.values())
    # Trading context strength
    trading_strength = len(trading_hits)

    # Weighted score (0-100)
    score = min(100, int(
        min(ml_depth * 5, 40)           # ML depth: 0-40
        + min(stage_breadth * 3, 30)    # Stage relevance: 0-30
        + min(trading_strength * 2, 20) # Trading context: 0-20
        + (10 if analysis.get("implementable") else 0)  # Bonus
    ))

    # Tier assignment
    if score >= 70:
        tier = "tier1_essential"
    elif score >= 50:
        tier = "tier2_valuable"
    elif score >= 30:
        tier = "tier3_reference"
    else:
        tier = "tier4_peripheral"

    return {
        "file": json_path.name,
        "paper_id": paper_id,
        "title": title,
        "ml_score": score,
        "tier": tier,
        "ml_methods": {k: sorted(v) for k, v in matched_ml_methods.items()},
        "ml_method_names": sorted(matched_ml_methods.keys()),
        "stages": {k: sorted(v) for k, v in matched_stages.items()},
        "stage_names": sorted(matched_stages.keys()),
        "trading_keywords": sorted(trading_hits),
        "implementable": analysis.get("implementable", False),
        "implementation_difficulty": analysis.get(
            "implementation_difficulty", "unknown"
        ),
        "practical_value": _extract_text(
            analysis.get("practical_value", "")
        )[:100],
        "trading_applications": [
            _extract_text(a)[:200]
            for a in (analysis.get("trading_applications", []) or [])[:4]
        ],
        "methodology_summary": _extract_text(
            analysis.get("methodology", "")
        )[:300],
    }


def _worker_init():
    """Silence warnings in child processes."""
    import warnings

    warnings.filterwarnings("ignore")


def scan_all_papers(
    analyses_dir: Path,
    limit: Optional[int] = None,
) -> List[Dict]:
    """Scan all analysis JSONs in parallel for ML trading papers."""
    json_files = sorted(analyses_dir.glob("*.json"))
    total = len(json_files)

    if limit:
        json_files = json_files[:limit]
        print(f"Scanning {len(json_files)} of {total:,} analyses (limited)...")
    else:
        print(f"Scanning {total:,} analyses for ML trading papers...")

    n_workers = min(mp.cpu_count() - 1, 8)
    ctx = mp.get_context("fork")
    results: List[Dict] = []
    found = 0

    with ctx.Pool(processes=n_workers, initializer=_worker_init) as pool:
        for i, result in enumerate(
            pool.imap_unordered(scan_paper, json_files, chunksize=500)
        ):
            if result is not None:
                results.append(result)
                found += 1
            if (i + 1) % 10000 == 0:
                print(f"  {i + 1:,}/{len(json_files):,} scanned... "
                      f"({found:,} ML papers found)")

    results.sort(key=lambda x: x["ml_score"], reverse=True)
    print(f"✓ Found {len(results):,} ML trading papers "
          f"out of {len(json_files):,} total")
    return results


# ──────────────────────────────────────────────────────────────────────
# V2 SCORE OVERLAY
# ──────────────────────────────────────────────────────────────────────


def overlay_v2_scores(
    results: List[Dict], scores_file: Path
) -> List[Dict]:
    """Merge V2 trading scores into ML filter results."""
    print(f"Loading V2 scores from {scores_file}...")
    with open(scores_file, "r") as f:
        data = json.load(f)

    # Build lookup by filename
    v2_lookup: Dict[str, Dict] = {}
    for s in data.get("all_scores", []):
        v2_lookup[s["file"]] = s

    merged = 0
    for r in results:
        v2 = v2_lookup.get(r["file"])
        if v2:
            r["v2_total_score"] = v2["total_score"]
            r["v2_strategy_score"] = v2["strategy_score"]
            r["v2_tier"] = v2["tier"]
            merged += 1
        else:
            r["v2_total_score"] = None
            r["v2_strategy_score"] = None
            r["v2_tier"] = None

    print(f"  Merged V2 scores for {merged:,}/{len(results):,} papers")
    return results


# ──────────────────────────────────────────────────────────────────────
# HTML REPORT GENERATOR
# ──────────────────────────────────────────────────────────────────────


def _escape(text: str) -> str:
    """HTML-escape text."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def generate_html(results: List[Dict], output_file: Path) -> None:
    """Generate dark-theme HTML report grouped by S1-S5 stages."""
    # ── Stats ──
    tier_counts = defaultdict(int)
    stage_counts = defaultdict(int)
    method_counts = defaultdict(int)
    for r in results:
        tier_counts[r["tier"]] += 1
        for s in r["stage_names"]:
            stage_counts[s] += 1
        for m in r["ml_method_names"]:
            method_counts[m] += 1

    top_methods = sorted(method_counts.items(), key=lambda x: -x[1])[:15]
    n_impl = sum(1 for r in results if r["implementable"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ML Papers for Trading Strategies Pipeline</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
                         Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6; color: #e0e0e0; background: #0d1117;
            padding: 20px;
        }}
        .container {{ max-width: 1500px; margin: 0 auto; }}
        h1 {{ color: #c9d1d9; margin-bottom: 8px; font-size: 2em; }}
        h2 {{
            color: #c9d1d9; margin: 30px 0 15px; padding-bottom: 8px;
            border-bottom: 2px solid #30363d; font-size: 1.5em;
        }}
        .subtitle {{ color: #8b949e; margin-bottom: 25px; font-size: 0.95em; }}

        /* ── Dashboard Grid ── */
        .dashboard {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 15px; margin-bottom: 30px;
        }}
        .dash-card {{
            background: #161b22; border: 1px solid #30363d;
            border-radius: 8px; padding: 20px;
        }}
        .dash-card h3 {{
            color: #8b949e; font-size: 0.85em;
            text-transform: uppercase; letter-spacing: 0.05em;
            margin-bottom: 12px;
        }}
        .big-number {{
            font-size: 2.5em; font-weight: 700; color: #58a6ff;
            line-height: 1;
        }}
        .big-label {{ color: #8b949e; font-size: 0.85em; margin-top: 4px; }}

        /* ── Tier bars ── */
        .tier-bar {{
            display: flex; align-items: center; margin: 6px 0;
            font-size: 0.9em;
        }}
        .tier-bar .label {{ width: 110px; color: #8b949e; }}
        .tier-bar .bar {{
            height: 20px; border-radius: 4px; min-width: 4px;
            transition: width 0.3s;
        }}
        .tier-bar .count {{
            margin-left: 8px; color: #c9d1d9; font-weight: 600;
        }}
        .bar-essential {{ background: #238636; }}
        .bar-valuable {{ background: #1f6feb; }}
        .bar-reference {{ background: #d29922; }}
        .bar-peripheral {{ background: #6e7681; }}

        /* ── Method tags ── */
        .method-grid {{
            display: flex; flex-wrap: wrap; gap: 6px;
        }}
        .method-tag {{
            background: #1c2128; border: 1px solid #30363d;
            padding: 4px 10px; border-radius: 12px;
            font-size: 0.8em; color: #c9d1d9;
        }}
        .method-tag .count {{
            color: #58a6ff; font-weight: 600; margin-left: 4px;
        }}

        /* ── Stage tabs ── */
        .stage-tabs {{
            display: flex; flex-wrap: wrap; gap: 8px;
            margin: 20px 0; padding: 15px;
            background: #161b22; border-radius: 8px;
            border: 1px solid #30363d;
        }}
        .stage-tab {{
            padding: 8px 16px; border-radius: 6px;
            cursor: pointer; font-size: 0.9em; font-weight: 500;
            border: 1px solid #30363d; background: #0d1117;
            color: #8b949e; transition: all 0.2s;
        }}
        .stage-tab:hover {{ border-color: #58a6ff; color: #c9d1d9; }}
        .stage-tab.active {{
            background: #1f6feb; border-color: #1f6feb;
            color: #fff;
        }}
        .stage-tab .badge {{
            background: rgba(255,255,255,0.15); padding: 2px 8px;
            border-radius: 10px; font-size: 0.8em; margin-left: 6px;
        }}

        /* ── Filters ── */
        .filters {{
            display: flex; flex-wrap: wrap; gap: 15px; align-items: center;
            margin-bottom: 20px; padding: 15px;
            background: #161b22; border-radius: 8px;
            border: 1px solid #30363d;
        }}
        .filters input, .filters select {{
            padding: 8px 12px; border: 1px solid #30363d;
            border-radius: 6px; background: #0d1117; color: #c9d1d9;
            font-size: 0.9em;
        }}
        .filters input:focus, .filters select:focus {{
            outline: none; border-color: #58a6ff;
        }}
        .filters label {{
            color: #8b949e; font-size: 0.85em; font-weight: 500;
        }}
        .filter-group {{ display: flex; flex-direction: column; gap: 4px; }}

        /* ── Paper cards ── */
        .paper {{
            background: #161b22; border: 1px solid #30363d;
            border-radius: 8px; padding: 20px; margin-bottom: 16px;
            transition: border-color 0.2s;
        }}
        .paper:hover {{ border-color: #58a6ff; }}
        .paper-header {{
            display: flex; justify-content: space-between;
            align-items: flex-start; margin-bottom: 12px;
        }}
        .paper-title {{ flex: 1; margin-right: 20px; }}
        .paper-title h3 {{
            color: #c9d1d9; font-size: 1.15em; margin-bottom: 6px;
        }}
        .paper-id {{
            color: #8b949e; font-size: 0.85em; font-family: monospace;
        }}

        .score-box {{ text-align: center; min-width: 90px; }}
        .ml-score {{
            font-size: 2.2em; font-weight: 700; line-height: 1;
        }}
        .score-essential {{ color: #3fb950; }}
        .score-valuable {{ color: #58a6ff; }}
        .score-reference {{ color: #d29922; }}
        .score-peripheral {{ color: #8b949e; }}
        .score-sub {{ font-size: 0.7em; color: #8b949e; margin-top: 4px; }}

        /* ── Badges ── */
        .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
        .badge {{
            display: inline-block; padding: 3px 10px;
            border-radius: 12px; font-size: 0.75em; font-weight: 500;
        }}
        .badge-stage {{
            background: #0d419d; color: #a5d6ff;
        }}
        .badge-ml {{
            background: #1c2128; border: 1px solid #3fb950;
            color: #7ee787;
        }}
        .badge-impl-yes {{
            background: #1a4731; color: #7ee787;
        }}
        .badge-impl-no {{
            background: #3d1a1a; color: #f85149;
        }}
        .badge-tier {{
            padding: 3px 10px; border-radius: 12px;
            font-size: 0.75em; font-weight: 600;
        }}
        .badge-tier1_essential {{
            background: #238636; color: #aff5b4;
        }}
        .badge-tier2_valuable {{
            background: #1f6feb; color: #a5d6ff;
        }}
        .badge-tier3_reference {{
            background: #9e6a03; color: #f8e3a1;
        }}
        .badge-tier4_peripheral {{
            background: #30363d; color: #8b949e;
        }}

        /* ── Detail grid ── */
        .detail-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px; margin: 12px 0;
        }}
        .detail-box {{
            background: #0d1117; padding: 12px;
            border-radius: 6px; border: 1px solid #21262d;
        }}
        .detail-box h4 {{
            color: #8b949e; font-size: 0.8em;
            text-transform: uppercase; margin-bottom: 6px;
        }}
        .detail-box p, .detail-box ul {{
            color: #b1bac4; font-size: 0.85em;
        }}
        .detail-box ul {{ padding-left: 18px; }}
        .detail-box li {{ margin-bottom: 3px; }}

        /* ── Actions ── */
        .actions {{
            display: flex; gap: 10px; margin-top: 12px;
            padding-top: 12px; border-top: 1px solid #21262d;
        }}
        .btn {{
            padding: 7px 14px; border-radius: 6px;
            font-size: 0.85em; font-weight: 500;
            cursor: pointer; border: none; transition: background 0.2s;
        }}
        .btn-primary {{ background: #238636; color: #fff; }}
        .btn-primary:hover {{ background: #2ea043; }}
        .btn-secondary {{ background: #30363d; color: #c9d1d9; }}
        .btn-secondary:hover {{ background: #484f58; }}

        @media (max-width: 768px) {{
            .detail-grid {{ grid-template-columns: 1fr; }}
            .paper-header {{ flex-direction: column; }}
            .score-box {{ margin-top: 10px; }}
        }}
    </style>
</head>
<body>
<div class="container">
    <h1>ML Papers for Trading Strategies Pipeline</h1>
    <div class="subtitle">
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} |
        {len(results):,} ML papers from ~60k analyses |
        Mapped to S1-S5 pipeline stages
    </div>

    <!-- ══ DASHBOARD ══ -->
    <div class="dashboard">
        <div class="dash-card">
            <h3>ML Papers Found</h3>
            <div class="big-number">{len(results):,}</div>
            <div class="big-label">{n_impl:,} implementable</div>
        </div>
        <div class="dash-card">
            <h3>Tier Distribution</h3>
            <div class="tier-bar">
                <span class="label">Essential</span>
                <div class="bar bar-essential"
                     style="width:{min(tier_counts['tier1_essential']/max(len(results),1)*400, 200)}px"></div>
                <span class="count">{tier_counts['tier1_essential']}</span>
            </div>
            <div class="tier-bar">
                <span class="label">Valuable</span>
                <div class="bar bar-valuable"
                     style="width:{min(tier_counts['tier2_valuable']/max(len(results),1)*400, 200)}px"></div>
                <span class="count">{tier_counts['tier2_valuable']}</span>
            </div>
            <div class="tier-bar">
                <span class="label">Reference</span>
                <div class="bar bar-reference"
                     style="width:{min(tier_counts['tier3_reference']/max(len(results),1)*400, 200)}px"></div>
                <span class="count">{tier_counts['tier3_reference']}</span>
            </div>
            <div class="tier-bar">
                <span class="label">Peripheral</span>
                <div class="bar bar-peripheral"
                     style="width:{min(tier_counts['tier4_peripheral']/max(len(results),1)*400, 200)}px"></div>
                <span class="count">{tier_counts['tier4_peripheral']}</span>
            </div>
        </div>
        <div class="dash-card">
            <h3>Pipeline Stage Coverage</h3>"""

    for stage in STAGE_KEYWORDS:
        cnt = stage_counts.get(stage, 0)
        pct = cnt / max(len(results), 1) * 100
        html += f"""
            <div class="tier-bar">
                <span class="label" style="width:170px">{_escape(stage)}</span>
                <div class="bar bar-valuable"
                     style="width:{min(pct * 2, 150)}px"></div>
                <span class="count">{cnt:,}</span>
            </div>"""

    html += """
        </div>
        <div class="dash-card">
            <h3>Top ML Methods</h3>
            <div class="method-grid">"""

    for method, cnt in top_methods:
        html += (
            f'<span class="method-tag">{_escape(method)}'
            f'<span class="count">{cnt:,}</span></span>'
        )

    html += """
            </div>
        </div>
    </div>

    <!-- ══ STAGE TABS ══ -->
    <div class="stage-tabs">
        <div class="stage-tab active" onclick="filterStage('all')">
            All<span class="badge">""" + f"{len(results):,}" + """</span>
        </div>"""

    for stage in STAGE_KEYWORDS:
        cnt = stage_counts.get(stage, 0)
        safe_id = stage.replace(" ", "_")
        html += f"""
        <div class="stage-tab" onclick="filterStage('{safe_id}')">
            {_escape(stage)}<span class="badge">{cnt:,}</span>
        </div>"""

    html += """
        <div class="stage-tab" onclick="filterStage('no_stage')">
            General ML<span class="badge">""" + f"""{sum(1 for r in results if not r['stage_names']):,}""" + """</span>
        </div>
    </div>

    <!-- ══ FILTERS ══ -->
    <div class="filters">
        <div class="filter-group">
            <label>Search title / keywords</label>
            <input type="text" id="searchInput" placeholder="e.g. pairs trading, LSTM..."
                   style="width: 280px;">
        </div>
        <div class="filter-group">
            <label>Min ML Score</label>
            <input type="number" id="minScore" value="0" min="0" max="100"
                   style="width: 80px;">
        </div>
        <div class="filter-group">
            <label>Implementable</label>
            <select id="implFilter">
                <option value="all">All</option>
                <option value="yes">Yes</option>
                <option value="no">No</option>
            </select>
        </div>
        <div class="filter-group">
            <label>ML Method</label>
            <select id="mlMethodFilter">
                <option value="all">All Methods</option>"""

    for method, _ in top_methods:
        html += f'<option value="{_escape(method.lower())}">{_escape(method)}</option>'

    html += """
            </select>
        </div>
        <div class="filter-group">
            <label>Tier</label>
            <select id="tierFilter">
                <option value="all">All Tiers</option>
                <option value="tier1_essential">Essential (70+)</option>
                <option value="tier2_valuable">Valuable (50-69)</option>
                <option value="tier3_reference">Reference (30-49)</option>
            </select>
        </div>
    </div>

    <!-- ══ PAPERS ══ -->
    <div id="papers">"""

    # ── Render each paper ──
    for i, paper in enumerate(results, 1):
        pid = paper["paper_id"]

        # PDF paths
        if pid.startswith("ssrn-"):
            pdf_id = pid.replace("ssrn-", "")
            pdf_path = f"./ssrn_papers/{pdf_id}.pdf"
            pdf_url = f"http://localhost:5555/open/ssrn/{pdf_id}"
        else:
            pdf_path = f"./arxiv_papers/{pid}.pdf"
            pdf_url = f"http://localhost:5555/open/arxiv/{pid}"

        # Score styling
        score = paper["ml_score"]
        tier = paper["tier"]
        score_class = {
            "tier1_essential": "score-essential",
            "tier2_valuable": "score-valuable",
            "tier3_reference": "score-reference",
        }.get(tier, "score-peripheral")

        # Stage data attributes for filtering
        stage_ids = " ".join(
            s.replace(" ", "_") for s in paper["stage_names"]
        )
        ml_methods_lower = " ".join(m.lower() for m in paper["ml_method_names"])

        impl = paper["implementable"]
        impl_diff = paper["implementation_difficulty"]

        # V2 overlay
        v2_score = paper.get("v2_total_score")
        v2_html = ""
        if v2_score is not None:
            v2_html = f'<div class="score-sub">V2: {v2_score}</div>'

        html += f"""
        <div class="paper"
             data-score="{score}"
             data-tier="{tier}"
             data-impl="{str(impl).lower()}"
             data-stages="{_escape(stage_ids)}"
             data-methods="{_escape(ml_methods_lower)}"
             data-title="{_escape(paper['title'].lower())}"
             data-search="{_escape((paper['title'] + ' ' + ml_methods_lower + ' ' + ' '.join(paper['trading_keywords'])).lower())}">
            <div class="paper-header">
                <div class="paper-title">
                    <h3>{i}. {_escape(paper['title'])}</h3>
                    <div class="paper-id">{_escape(pid)}</div>
                    <div class="badges">
                        <span class="badge badge-{tier}">
                            {tier.replace('_', ' ').title()}</span>
                        <span class="badge {'badge-impl-yes' if impl else 'badge-impl-no'}">
                            {'Implementable' if impl else 'Not implementable'}
                            ({_escape(impl_diff)})</span>"""

        for stage in paper["stage_names"]:
            html += f"""
                        <span class="badge badge-stage">{_escape(stage)}</span>"""

        html += f"""
                    </div>
                </div>
                <div class="score-box">
                    <div class="ml-score {score_class}">{score}</div>
                    <div class="score-sub">ML Score</div>
                    {v2_html}
                </div>
            </div>

            <div class="detail-grid">
                <div class="detail-box">
                    <h4>ML Methods</h4>
                    <div class="method-grid" style="margin-top:4px">"""

        for method in paper["ml_method_names"]:
            html += f'<span class="badge badge-ml">{_escape(method)}</span>'

        html += """
                    </div>
                </div>
                <div class="detail-box">
                    <h4>Trading Applications</h4>"""

        if paper["trading_applications"]:
            html += "<ul>"
            for app in paper["trading_applications"]:
                html += f"<li>{_escape(app)}</li>"
            html += "</ul>"
        else:
            html += '<p style="color:#6e7681">No specific applications listed</p>'

        html += f"""
                </div>
                <div class="detail-box" style="grid-column: 1 / -1">
                    <h4>Methodology</h4>
                    <p>{_escape(paper['methodology_summary'])}</p>
                </div>
            </div>

            <div class="actions">
                <button class="btn btn-primary"
                        onclick="openPDF('{pdf_url}', '{_escape(pid)}')">
                    Open in Preview</button>
                <button class="btn btn-secondary"
                        onclick="copyPath('{_escape(pdf_path)}')">
                    Copy Path</button>
                <span style="color:#8b949e; font-size:0.8em; margin-left:10px;
                             font-family:monospace">{_escape(pid)}</span>
            </div>
        </div>"""

    # ── JavaScript ──
    html += """
    </div>
</div>

<script>
    let activeStage = 'all';

    function filterStage(stage) {
        activeStage = stage;
        document.querySelectorAll('.stage-tab').forEach(t => t.classList.remove('active'));
        event.target.closest('.stage-tab').classList.add('active');
        applyFilters();
    }

    function applyFilters() {
        const search = document.getElementById('searchInput').value.toLowerCase();
        const minScore = parseInt(document.getElementById('minScore').value) || 0;
        const implVal = document.getElementById('implFilter').value;
        const mlMethod = document.getElementById('mlMethodFilter').value;
        const tierVal = document.getElementById('tierFilter').value;

        document.querySelectorAll('.paper').forEach(el => {
            const score = parseInt(el.dataset.score);
            const impl = el.dataset.impl === 'true';
            const stages = el.dataset.stages;
            const methods = el.dataset.methods;
            const searchText = el.dataset.search;
            const tier = el.dataset.tier;

            let show = true;

            // Stage filter
            if (activeStage !== 'all') {
                if (activeStage === 'no_stage') {
                    if (stages.trim() !== '') show = false;
                } else {
                    if (!stages.includes(activeStage)) show = false;
                }
            }

            // Text search
            if (search && !searchText.includes(search)) show = false;

            // Min score
            if (score < minScore) show = false;

            // Implementable
            if (implVal === 'yes' && !impl) show = false;
            if (implVal === 'no' && impl) show = false;

            // ML method
            if (mlMethod !== 'all' && !methods.includes(mlMethod)) show = false;

            // Tier
            if (tierVal !== 'all' && tier !== tierVal) show = false;

            el.style.display = show ? 'block' : 'none';
        });
    }

    document.getElementById('searchInput').addEventListener('input', applyFilters);
    document.getElementById('minScore').addEventListener('input', applyFilters);
    document.getElementById('implFilter').addEventListener('change', applyFilters);
    document.getElementById('mlMethodFilter').addEventListener('change', applyFilters);
    document.getElementById('tierFilter').addEventListener('change', applyFilters);

    function openPDF(url, paperId) {
        fetch(url)
            .then(r => r.json())
            .then(data => {
                if (data.success) {
                    const n = document.createElement('div');
                    n.style.cssText = 'position:fixed;top:20px;right:20px;' +
                        'background:#238636;color:#fff;padding:14px 20px;' +
                        'border-radius:8px;z-index:10000;' +
                        'box-shadow:0 4px 12px rgba(0,0,0,0.5);font-size:0.95em';
                    n.textContent = 'Opening ' + data.filename + ' in Preview.app';
                    document.body.appendChild(n);
                    setTimeout(() => n.remove(), 3000);
                } else { alert('Error: ' + data.error); }
            })
            .catch(() => {
                alert('PDF Opener Server not running!\\n\\n' +
                      'Start it:\\n  python3 research_papers/open_pdf_server.py');
            });
    }

    function copyPath(path) {
        navigator.clipboard.writeText(path).then(() => {
            const n = document.createElement('div');
            n.style.cssText = 'position:fixed;top:20px;right:20px;' +
                'background:#1f6feb;color:#fff;padding:14px 20px;' +
                'border-radius:8px;z-index:10000;' +
                'box-shadow:0 4px 12px rgba(0,0,0,0.5);font-size:0.95em';
            n.textContent = 'Path copied to clipboard';
            document.body.appendChild(n);
            setTimeout(() => n.remove(), 2000);
        });
    }
</script>
</body>
</html>"""

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n✓ HTML report: {output_file}")
    print(f"  Papers: {len(results):,}")
    print(f"  Open: open {output_file}")


# ──────────────────────────────────────────────────────────────────────
# JSON EXPORT
# ──────────────────────────────────────────────────────────────────────


def save_json(results: List[Dict], output_file: Path) -> None:
    """Save ML filter results as JSON for downstream use."""
    tier_counts = defaultdict(int)
    stage_counts = defaultdict(int)
    for r in results:
        tier_counts[r["tier"]] += 1
        for s in r["stage_names"]:
            stage_counts[s] += 1

    report = {
        "generated_at": datetime.now().isoformat(),
        "total_ml_papers": len(results),
        "tier_distribution": dict(tier_counts),
        "stage_distribution": dict(stage_counts),
        "papers": results,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"✓ JSON saved: {output_file} ({output_file.stat().st_size / 1e6:.1f} MB)")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Find ML papers applicable to trading_strategies/lib/ "
            "S1-S5 pipeline. Scans 60k paper analyses, filters for "
            "ML + trading context, maps to pipeline stages."
        )
    )
    parser.add_argument(
        "--analyses-dir", "-d",
        default="./paper_analyses",
        help="Directory with paper analysis JSONs",
    )
    parser.add_argument(
        "--scores", "-s",
        default=None,
        help="Optional V2 scores file for overlay (paper_scores_v2.json)",
    )
    parser.add_argument(
        "--output-html", "-o",
        default="outputs/ml_trading_papers.html",
        help="Output HTML report path",
    )
    parser.add_argument(
        "--output-json", "-j",
        default="outputs/ml_trading_papers.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--limit", "-l",
        type=int, default=None,
        help="Limit number of analyses to scan (for testing)",
    )
    parser.add_argument(
        "--min-tier",
        type=int, default=4, choices=[1, 2, 3, 4],
        help="Min tier to include in HTML (1=essential only, 4=all)",
    )

    args = parser.parse_args()

    analyses_dir = Path(args.analyses_dir)
    if not analyses_dir.exists():
        print(f"ERROR: Analyses directory not found: {analyses_dir}")
        print("Mount the DATA volume or specify --analyses-dir")
        sys.exit(1)

    # ── Scan ──
    results = scan_all_papers(analyses_dir, limit=args.limit)

    if not results:
        print("No ML trading papers found.")
        sys.exit(0)

    # ── V2 overlay ──
    if args.scores:
        scores_path = Path(args.scores)
        if scores_path.exists():
            results = overlay_v2_scores(results, scores_path)
        else:
            print(f"WARNING: V2 scores file not found: {scores_path}")

    # ── Filter by tier ──
    tier_order = {
        "tier1_essential": 1,
        "tier2_valuable": 2,
        "tier3_reference": 3,
        "tier4_peripheral": 4,
    }
    filtered = [
        r for r in results
        if tier_order.get(r["tier"], 99) <= args.min_tier
    ]

    # ── Print summary ──
    print("\n" + "=" * 70)
    print("ML PAPERS FOR TRADING STRATEGIES PIPELINE")
    print("=" * 70)

    tier_counts = defaultdict(int)
    for r in results:
        tier_counts[r["tier"]] += 1

    print(f"\nTotal ML trading papers: {len(results):,}")
    print(f"  Essential (>=70): {tier_counts['tier1_essential']:,}")
    print(f"  Valuable  (50-69): {tier_counts['tier2_valuable']:,}")
    print(f"  Reference (30-49): {tier_counts['tier3_reference']:,}")
    print(f"  Peripheral (<30): {tier_counts['tier4_peripheral']:,}")

    print("\nPipeline Stage Coverage:")
    stage_counts = defaultdict(int)
    for r in results:
        for s in r["stage_names"]:
            stage_counts[s] += 1
    for stage in STAGE_KEYWORDS:
        print(f"  {stage}: {stage_counts.get(stage, 0):,}")

    print("\nTop 10 papers:")
    for i, p in enumerate(results[:10], 1):
        stages = ", ".join(p["stage_names"][:3]) or "General ML"
        methods = ", ".join(p["ml_method_names"][:3])
        print(f"  {i:2d}. [{p['ml_score']:3d}] {p['title'][:65]}")
        print(f"      ML: {methods}")
        print(f"      Stages: {stages}")

    # ── Save outputs ──
    save_json(results, Path(args.output_json))
    generate_html(filtered, Path(args.output_html))

    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("  1. Start PDF server: python3 research_papers/open_pdf_server.py")
    print(f"  2. Open report: open {args.output_html}")
    print("=" * 70)


if __name__ == "__main__":
    main()
