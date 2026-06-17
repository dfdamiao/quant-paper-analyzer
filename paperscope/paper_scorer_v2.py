#!/usr/bin/env python3
"""
Paper Analysis Scorer V2 - Trading-focused scoring with strict filtering
Heavily penalizes non-trading papers, rewards actionable trading strategies
Based on López de Prado's emphasis on implementable, profitable strategies
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class PaperScorerV2:
    """Score papers with strict focus on trading implementation"""

    # Non-trading topics to reject (auto-score 0)
    REJECT_KEYWORDS = {
        "editorial board", "journal diversity", "corporate governance",
        "climate finance", "esg", "corporate social responsibility",
        "sustainability", "gender diversity", "board composition",
        "financial literacy", "consumer protection", "financial fraud",
        "banking regulation", "capital structure", "dividend policy",
        "mergers and acquisitions", "corporate culture", "ceo compensation",
        # Cryptocurrency-related (added 2026-01-29)
        "cryptocurrency", "crypto currency", "bitcoin", "ethereum",
        "blockchain trading", "crypto trading", "digital currency",
        "altcoin", "defi", "decentralized finance", "crypto market",
        "crypto asset", "token", "nft", "non-fungible",
    }

    # Core trading strategies (highest value)
    CORE_TRADING_STRATEGIES = {
        "pairs trading": 15,
        "statistical arbitrage": 15,
        "mean reversion": 12,
        "cointegration": 12,
        "momentum": 10,
        "trend following": 10,
        "market making": 12,
        "order flow": 10,
        "high frequency": 10,
        "algorithmic trading": 8,
    }

    # Advanced trading concepts
    ADVANCED_TRADING = {
        "volatility trading": 10,
        "options strategy": 10,
        "arbitrage": 9,
        "liquidity provision": 9,
        "execution algorithm": 9,
        "optimal execution": 9,
        "portfolio optimization": 8,
        "risk parity": 8,
        "factor investing": 8,
        "alpha generation": 9,
    }

    # Quantitative methods (valuable for implementation)
    QUANT_METHODS = {
        "machine learning": 8,
        "reinforcement learning": 9,
        "deep learning": 7,
        "time series": 7,
        "cointegration test": 8,
        "kalman filter": 8,
        "garch": 7,
        "var": 6,
        "monte carlo": 6,
        "backtesting": 9,
    }

    # Market microstructure (important for execution)
    MICROSTRUCTURE = {
        "market microstructure": 10,
        "order book": 9,
        "price discovery": 8,
        "bid ask spread": 8,
        "transaction cost": 8,
        "market impact": 8,
        "slippage": 7,
    }

    def __init__(self, analyses_dir: str = None):
        """Initialize scorer"""
        if analyses_dir is None:
            analyses_dir = Path("./paper_analyses")
        self.analyses_dir = Path(analyses_dir)
        self.scores = []

    def _extract_text_recursive(self, obj) -> str:
        """Recursively extract text from nested structures"""
        if obj is None:
            return ""
        elif isinstance(obj, str):
            return obj.strip()
        elif isinstance(obj, (int, float, bool)):
            return str(obj)
        elif isinstance(obj, dict):
            texts = [self._extract_text_recursive(v) for v in obj.values()]
            return " ".join(t for t in texts if t)
        elif isinstance(obj, list):
            texts = [self._extract_text_recursive(item) for item in obj]
            return " ".join(t for t in texts if t)
        else:
            return str(obj)

    def should_reject(self, analysis: Dict) -> Tuple[bool, str]:
        """
        Check if paper should be auto-rejected
        Returns: (should_reject, reason)
        """
        # Combine all text for rejection check
        all_text = " ".join([
            self._extract_text_recursive(analysis.get("title", "")),
            self._extract_text_recursive(analysis.get("main_contribution", "")),
            self._extract_text_recursive(analysis.get("trading_applications", [])),
        ]).lower()

        # Check for rejection keywords
        for keyword in self.REJECT_KEYWORDS:
            if keyword in all_text:
                return True, f"Non-trading topic: {keyword}"

        # Reject if no trading applications AND not implementable
        trading_apps = analysis.get("trading_applications", []) or []
        trading_text = self._extract_text_recursive(trading_apps).strip()
        implementable = analysis.get("implementable", False)

        if not trading_text and not implementable:
            return True, "No trading applications and not implementable"

        # Reject if practical value is explicitly "none" or "low"
        practical_value = str(analysis.get("practical_value", "")).lower()
        if "none" in practical_value or practical_value == "low":
            if not trading_text:  # Only reject if also no trading apps
                return True, f"Low practical value ({practical_value})"

        return False, ""

    def calculate_trading_strategy_score(self, analysis: Dict) -> Tuple[int, List[str]]:
        """
        Calculate score based on trading strategy relevance (0-40 points)
        This is the PRIMARY score - papers must score well here
        """
        score = 0
        reasons = []

        # Get all text
        all_text = " ".join([
            self._extract_text_recursive(analysis.get("main_contribution", "")),
            self._extract_text_recursive(analysis.get("methodology", "")),
            self._extract_text_recursive(analysis.get("key_findings", [])),
            self._extract_text_recursive(analysis.get("trading_applications", [])),
            self._extract_text_recursive(analysis.get("actionable_insights", [])),
        ]).lower()

        # Core trading strategies (can get multiple matches)
        matched_strategies = []
        for keyword, points in self.CORE_TRADING_STRATEGIES.items():
            if keyword in all_text:
                score += points
                matched_strategies.append(keyword)

        if matched_strategies:
            reasons.append(f"Core strategies: {', '.join(matched_strategies[:3])}")

        # Advanced trading (best match only)
        max_advanced = 0
        matched_advanced = []
        for keyword, points in self.ADVANCED_TRADING.items():
            if keyword in all_text:
                max_advanced = max(max_advanced, points)
                matched_advanced.append(keyword)
        score += max_advanced
        if matched_advanced:
            reasons.append(f"Advanced: {', '.join(matched_advanced[:2])}")

        return min(score, 40), reasons

    def calculate_implementation_score(self, analysis: Dict) -> Tuple[int, List[str]]:
        """
        Calculate implementation feasibility (0-30 points)
        Focus on actionable, reproducible strategies
        """
        score = 0
        reasons = []

        # Implementable flag is critical
        implementable = analysis.get("implementable", False)
        impl_difficulty = analysis.get("implementation_difficulty", "").lower()

        if implementable:
            if impl_difficulty == "low":
                score += 15
                reasons.append("Low implementation difficulty")
            elif impl_difficulty == "medium":
                score += 10
                reasons.append("Medium implementation difficulty")
            elif impl_difficulty == "high":
                score += 5
                reasons.append("High implementation difficulty")
            else:
                score += 8  # implementable but difficulty unknown
                reasons.append("Implementable")

        # Count trading applications
        trading_apps = analysis.get("trading_applications", []) or []
        num_apps = len([a for a in trading_apps if self._extract_text_recursive(a).strip()])
        if num_apps >= 3:
            score += 10
            reasons.append(f"{num_apps} trading applications")
        elif num_apps >= 1:
            score += 5

        # Quantitative results (shows empirical validation)
        quant_results = analysis.get("quantitative_results", []) or []
        num_results = len([r for r in quant_results if self._extract_text_recursive(r).strip()])
        if num_results >= 3:
            score += 5
            reasons.append(f"{num_results} quantitative results")

        return min(score, 30), reasons

    def calculate_methodology_score(self, analysis: Dict) -> Tuple[int, List[str]]:
        """
        Calculate methodology quality (0-30 points)
        Reward proper quant methods and market microstructure understanding
        """
        score = 0
        reasons = []

        all_text = " ".join([
            self._extract_text_recursive(analysis.get("methodology", "")),
            self._extract_text_recursive(analysis.get("main_contribution", "")),
        ]).lower()

        # Quant methods (best match)
        max_quant = 0
        matched_quant = []
        for keyword, points in self.QUANT_METHODS.items():
            if keyword in all_text:
                max_quant = max(max_quant, points)
                matched_quant.append(keyword)
        score += max_quant
        if matched_quant:
            reasons.append(f"Quant methods: {', '.join(matched_quant[:2])}")

        # Microstructure (best match)
        max_micro = 0
        matched_micro = []
        for keyword, points in self.MICROSTRUCTURE.items():
            if keyword in all_text:
                max_micro = max(max_micro, points)
                matched_micro.append(keyword)
        score += max_micro
        if matched_micro:
            reasons.append(f"Microstructure: {', '.join(matched_micro[:2])}")

        # Statistical rigor
        stat_rigor = analysis.get("statistical_rigor", "").lower()
        if "high" in stat_rigor:
            score += 8
            reasons.append("High statistical rigor")
        elif "medium" in stat_rigor:
            score += 4

        # Reproducibility
        reproducibility = str(analysis.get("reproducibility", "")).lower()
        if "high" in reproducibility:
            score += 4
            reasons.append("High reproducibility")

        return min(score, 30), reasons

    def score_paper(self, json_file: Path) -> Dict:
        """Score a single paper analysis"""
        try:
            with open(json_file, 'r') as f:
                analysis = json.load(f)

            paper_id = analysis.get("arxiv_id", "unknown")
            title = analysis.get("title", "Unknown")

            # Check for auto-rejection
            should_reject, reject_reason = self.should_reject(analysis)
            if should_reject:
                return {
                    "file": json_file.name,
                    "paper_id": paper_id,
                    "title": title,
                    "total_score": 0,
                    "strategy_score": 0,
                    "implementation_score": 0,
                    "methodology_score": 0,
                    "tier": "rejected",
                    "reject_reason": reject_reason,
                    "reasons": {
                        "strategy": [reject_reason],
                        "implementation": [],
                        "methodology": [],
                    },
                }

            # Calculate scores
            strategy_score, strategy_reasons = self.calculate_trading_strategy_score(analysis)
            impl_score, impl_reasons = self.calculate_implementation_score(analysis)
            method_score, method_reasons = self.calculate_methodology_score(analysis)

            total_score = strategy_score + impl_score + method_score

            # Strict tiering (max 100: 40 strategy + 30 implementation + 30 methodology)
            if total_score >= 70:
                tier = "tier1_must_read"  # Top papers with strong trading focus
            elif total_score >= 55:
                tier = "tier2_high_value"  # Good implementable strategies
            elif total_score >= 40:
                tier = "tier3_review"  # Worth reviewing
            elif total_score >= 25:
                tier = "tier4_maybe"  # Marginal value
            else:
                tier = "tier5_low_value"  # Minimal trading relevance

            return {
                "file": json_file.name,
                "paper_id": paper_id,
                "title": title,
                "total_score": total_score,
                "strategy_score": strategy_score,
                "implementation_score": impl_score,
                "methodology_score": method_score,
                "tier": tier,
                "reasons": {
                    "strategy": strategy_reasons,
                    "implementation": impl_reasons,
                    "methodology": method_reasons,
                },
                "implementable": analysis.get("implementable", False),
                "implementation_difficulty": analysis.get("implementation_difficulty", "unknown"),
            }

        except Exception as e:
            print(f"Error scoring {json_file.name}: {e}")
            return None

    def score_all_papers(self, limit: int = None) -> List[Dict]:
        """Score all papers in analyses directory"""
        print(f"Scanning {self.analyses_dir}...")

        json_files = sorted(self.analyses_dir.glob("*.json"))
        total_files = len(json_files)

        if limit:
            json_files = json_files[:limit]
            print(f"Processing {len(json_files)} of {total_files} papers (limited)")
        else:
            print(f"Processing {total_files} papers...")

        scores = []
        rejected_count = 0

        for i, json_file in enumerate(json_files):
            if i > 0 and i % 5000 == 0:
                print(f"  Processed {i}/{len(json_files)} papers... ({rejected_count} rejected)")

            score_result = self.score_paper(json_file)
            if score_result:
                scores.append(score_result)
                if score_result.get("tier") == "rejected":
                    rejected_count += 1

        print(f"✓ Scored {len(scores)} papers ({rejected_count} rejected)")
        self.scores = scores
        return scores

    def generate_report(self, output_file: str = None):
        """Generate scoring report"""
        if not self.scores:
            print("No scores to report. Run score_all_papers() first.")
            return

        if output_file is None:
            output_file = "./paper_scores_v2.json"

        # Sort by total score
        sorted_scores = sorted(self.scores, key=lambda x: x["total_score"], reverse=True)

        # Statistics
        tier_counts = defaultdict(int)
        for score in sorted_scores:
            tier_counts[score["tier"]] += 1

        # Generate report
        report = {
            "generated_at": datetime.now().isoformat(),
            "scoring_version": "v2_trading_focused",
            "total_papers": len(sorted_scores),
            "tier_distribution": dict(tier_counts),
            "score_statistics": {
                "mean": sum(s["total_score"] for s in sorted_scores) / len(sorted_scores),
                "median": sorted_scores[len(sorted_scores)//2]["total_score"],
                "max": sorted_scores[0]["total_score"],
                "min": sorted_scores[-1]["total_score"],
            },
            "top_50_papers": sorted_scores[:50],
            "all_scores": sorted_scores,
        }

        # Save report
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\n✓ Report saved to {output_path}")

        # Print summary
        print("\n" + "="*80)
        print("TRADING-FOCUSED SCORING SUMMARY (V2)")
        print("="*80)
        print(f"Total papers analyzed: {len(sorted_scores)}")
        print("\nTier Distribution:")
        print(f"  Tier 1 (Must Read, ≥70): {tier_counts['tier1_must_read']}")
        print(f"  Tier 2 (High Value, 55-69): {tier_counts['tier2_high_value']}")
        print(f"  Tier 3 (Review, 40-54): {tier_counts['tier3_review']}")
        print(f"  Tier 4 (Maybe, 25-39): {tier_counts['tier4_maybe']}")
        print(f"  Tier 5 (Low Value, 1-24): {tier_counts['tier5_low_value']}")
        print(f"  Rejected (0, non-trading): {tier_counts['rejected']}")

        print("\nScore Statistics:")
        print(f"  Mean: {report['score_statistics']['mean']:.1f}")
        print(f"  Median: {report['score_statistics']['median']}")
        print(f"  Range: {report['score_statistics']['min']} - {report['score_statistics']['max']}")

        print("\nTop 10 Papers:")
        for i, paper in enumerate(sorted_scores[:10], 1):
            print(f"\n{i}. {paper['title'][:70]}")
            print(f"   Score: {paper['total_score']} "
                  f"(Strategy:{paper['strategy_score']} "
                  f"Impl:{paper['implementation_score']} "
                  f"Method:{paper['methodology_score']})")
            print(f"   Tier: {paper['tier']} | Implementable: {paper['implementable']}")
            if paper['reasons']['strategy']:
                print(f"   → {paper['reasons']['strategy'][0]}")

        return report


def main():
    """Run paper scoring with trading focus"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Score papers with strict trading strategy focus (V2)"
    )
    parser.add_argument(
        "--analyses-dir",
        "-d",
        default=None,
        help="Directory containing paper analysis JSONs",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file for scores (default: ./paper_scores_v2.json)",
    )
    parser.add_argument(
        "--limit",
        "-l",
        type=int,
        help="Limit number of papers (for testing)",
    )

    args = parser.parse_args()

    scorer = PaperScorerV2(analyses_dir=args.analyses_dir)
    scorer.score_all_papers(limit=args.limit)
    scorer.generate_report(output_file=args.output)


if __name__ == "__main__":
    main()
