#!/usr/bin/env python3
"""
Generate HTML viewer for scored papers with direct PDF links
Includes title, score breakdown, keywords, and PDF access from DATA volume
"""
import json
from pathlib import Path
from datetime import datetime


def generate_html(scores_file: str, output_file: str, min_tier: int = 1):
    """
    Generate HTML report for scored papers

    Args:
        scores_file: Path to paper_scores_v2.json
        output_file: Path for output HTML
        min_tier: Minimum tier to include (1=must_read, 2=high_value, etc.)
    """
    # Load scores
    with open(scores_file, 'r') as f:
        data = json.load(f)

    # Filter by tier
    tier_order = {
        "tier1_must_read": 1,
        "tier2_high_value": 2,
        "tier3_review": 3,
        "tier4_maybe": 4,
        "tier5_low_value": 5,
        "rejected": 6,
    }

    papers = [p for p in data['all_scores'] if tier_order.get(p['tier'], 99) <= min_tier]

    # Sort by total score descending
    papers = sorted(papers, key=lambda x: x['total_score'], reverse=True)

    # Generate HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scored Research Papers - Trading Strategies</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: #e0e0e0;
            background: #121212;
            padding: 20px;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: #1e1e1e;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.4);
        }}

        h1 {{
            color: #e0e0e0;
            margin-bottom: 10px;
            font-size: 2em;
        }}

        .meta {{
            color: #9e9e9e;
            margin-bottom: 30px;
            font-size: 0.9em;
        }}

        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
            padding: 20px;
            background: #2a2a2a;
            border-radius: 6px;
        }}

        .stat {{
            text-align: center;
        }}

        .stat-value {{
            font-size: 2em;
            font-weight: bold;
            color: #64b5f6;
        }}

        .stat-label {{
            font-size: 0.9em;
            color: #9e9e9e;
            margin-top: 5px;
        }}

        .filters {{
            margin-bottom: 20px;
            padding: 15px;
            background: #2a2a2a;
            border-radius: 6px;
        }}

        .filter-group {{
            display: inline-block;
            margin-right: 20px;
            margin-bottom: 10px;
        }}

        .filter-group label {{
            font-weight: 500;
            margin-right: 8px;
            color: #bdbdbd;
        }}

        .filter-group input, .filter-group select {{
            padding: 6px 12px;
            border: 1px solid #444;
            border-radius: 4px;
            font-size: 0.9em;
            background: #333;
            color: #e0e0e0;
        }}

        .paper {{
            border: 1px solid #333;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            background: #252525;
            transition: box-shadow 0.2s;
        }}

        .paper:hover {{
            box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        }}

        .paper-header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 15px;
        }}

        .paper-title {{
            flex: 1;
            margin-right: 20px;
        }}

        .paper-title h3 {{
            color: #e0e0e0;
            margin-bottom: 8px;
            font-size: 1.3em;
        }}

        .paper-id {{
            color: #9e9e9e;
            font-size: 0.9em;
            font-family: monospace;
        }}

        .score-box {{
            text-align: center;
            min-width: 100px;
        }}

        .total-score {{
            font-size: 2.5em;
            font-weight: bold;
            line-height: 1;
        }}

        .score-tier1 {{ color: #66bb6a; }}
        .score-tier2 {{ color: #64b5f6; }}
        .score-tier3 {{ color: #ffa726; }}

        .score-breakdown {{
            font-size: 0.75em;
            color: #9e9e9e;
            margin-top: 5px;
        }}

        .tier-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 0.8em;
            font-weight: 500;
            margin-top: 5px;
        }}

        .tier1_must_read {{
            background: #1b5e20;
            color: #a5d6a7;
        }}

        .tier2_high_value {{
            background: #0d47a1;
            color: #90caf9;
        }}

        .tier3_review {{
            background: #e65100;
            color: #ffcc80;
        }}

        .paper-details {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin-bottom: 15px;
        }}

        .detail-section {{
            background: #2a2a2a;
            padding: 12px;
            border-radius: 6px;
        }}

        .detail-title {{
            font-weight: 600;
            color: #bdbdbd;
            margin-bottom: 6px;
            font-size: 0.9em;
        }}

        .detail-content {{
            font-size: 0.85em;
            color: #b0b0b0;
        }}

        .detail-content ul {{
            padding-left: 20px;
        }}

        .detail-content li {{
            margin-bottom: 3px;
        }}

        .keywords {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 6px;
        }}

        .keyword {{
            background: #1a3a5c;
            color: #90caf9;
            padding: 3px 10px;
            border-radius: 12px;
            font-size: 0.8em;
        }}

        .actions {{
            display: flex;
            gap: 10px;
            margin-top: 15px;
            padding-top: 15px;
            border-top: 1px solid #333;
        }}

        .btn {{
            display: inline-block;
            padding: 8px 16px;
            text-decoration: none;
            border-radius: 6px;
            font-size: 0.9em;
            font-weight: 500;
            transition: background 0.2s;
            cursor: pointer;
            border: none;
        }}

        .btn-primary {{
            background: #1565c0;
            color: #e0e0e0;
        }}

        .btn-primary:hover {{
            background: #1976d2;
        }}

        .btn-secondary {{
            background: #424242;
            color: #e0e0e0;
        }}

        .btn-secondary:hover {{
            background: #616161;
        }}

        .implementation-badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 0.8em;
            font-weight: 500;
            margin-left: 8px;
        }}

        .impl-yes {{
            background: #1b5e20;
            color: #a5d6a7;
        }}

        .impl-no {{
            background: #b71c1c;
            color: #ef9a9a;
        }}

        .diff-low {{ color: #66bb6a; }}
        .diff-medium {{ color: #ffa726; }}
        .diff-high {{ color: #ef5350; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Research Papers - Trading Strategy Analysis</h1>
        <div class="meta">
            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
            Scoring Version: V2 (Trading-Focused) |
            Total Papers: {len(papers):,}
        </div>

        <div class="stats">
            <div class="stat">
                <div class="stat-value">{data['tier_distribution'].get('tier1_must_read', 0):,}</div>
                <div class="stat-label">Tier 1 (Must Read)</div>
            </div>
            <div class="stat">
                <div class="stat-value">{data['tier_distribution'].get('tier2_high_value', 0):,}</div>
                <div class="stat-label">Tier 2 (High Value)</div>
            </div>
            <div class="stat">
                <div class="stat-value">{data['score_statistics']['mean']:.1f}</div>
                <div class="stat-label">Mean Score</div>
            </div>
            <div class="stat">
                <div class="stat-value">{data['score_statistics']['max']}</div>
                <div class="stat-label">Max Score</div>
            </div>
        </div>

        <div class="filters">
            <div class="filter-group">
                <label>Search:</label>
                <input type="text" id="searchInput" placeholder="Title, keywords..." style="width: 300px; background: #333; color: #e0e0e0; border: 1px solid #444;">
            </div>
            <div class="filter-group">
                <label>Min Score:</label>
                <input type="number" id="minScore" value="0" min="0" max="100" style="width: 80px; background: #333; color: #e0e0e0; border: 1px solid #444;">
            </div>
            <div class="filter-group">
                <label>Implementable:</label>
                <select id="implFilter">
                    <option value="all">All</option>
                    <option value="yes">Yes</option>
                    <option value="no">No</option>
                </select>
            </div>
        </div>

        <div id="papers">
"""

    # Add each paper
    for i, paper in enumerate(papers, 1):
        paper_id = paper['paper_id']

        # Determine PDF path/URL (arXiv vs SSRN)
        if paper_id.startswith('ssrn-'):
            pdf_id = paper_id.replace('ssrn-', '')
            pdf_path = f"./ssrn_papers/{pdf_id}.pdf"
            pdf_opener_url = f"http://localhost:5555/open/ssrn/{pdf_id}"
        else:
            pdf_path = f"./arxiv_papers/{paper_id}.pdf"
            pdf_opener_url = f"http://localhost:5555/open/arxiv/{paper_id}"

        # Score color class
        score = paper['total_score']
        if score >= 70:
            score_class = "score-tier1"
        elif score >= 55:
            score_class = "score-tier2"
        else:
            score_class = "score-tier3"

        # Tier badge
        tier = paper['tier']
        tier_display = tier.replace('_', ' ').title()

        # Implementation status
        impl = paper.get('implementable', False)
        impl_diff = paper.get('implementation_difficulty', 'unknown')
        impl_badge_class = "impl-yes" if impl else "impl-no"
        impl_text = f"Implementable ({impl_diff})" if impl else "Not implementable"

        # Extract keywords from reasons
        strategy_reasons = paper['reasons'].get('strategy', [])
        impl_reasons = paper['reasons'].get('implementation', [])
        method_reasons = paper['reasons'].get('methodology', [])

        all_keywords = []
        for reason in strategy_reasons + impl_reasons + method_reasons:
            # Extract keywords from reason strings
            if 'strategies:' in reason.lower():
                keywords = reason.split(':')[1].strip().split(', ')
                all_keywords.extend(keywords[:3])
            elif 'methods:' in reason.lower():
                keywords = reason.split(':')[1].strip().split(', ')
                all_keywords.extend(keywords[:2])
            elif 'microstructure:' in reason.lower():
                keywords = reason.split(':')[1].strip().split(', ')
                all_keywords.extend(keywords[:2])

        # Deduplicate and limit
        all_keywords = list(dict.fromkeys(all_keywords))[:8]

        html += f"""
            <div class="paper" data-score="{score}" data-impl="{impl}" data-title="{paper['title'].lower()}" data-keywords="{' '.join(all_keywords).lower()}">
                <div class="paper-header">
                    <div class="paper-title">
                        <h3>{i}. {paper['title']}</h3>
                        <div class="paper-id">{paper_id}</div>
                        <span class="tier-badge {tier}">{tier_display}</span>
                        <span class="implementation-badge {impl_badge_class}">{impl_text}</span>
                    </div>
                    <div class="score-box">
                        <div class="total-score {score_class}">{score}</div>
                        <div class="score-breakdown">
                            S:{paper['strategy_score']}
                            I:{paper['implementation_score']}
                            M:{paper['methodology_score']}
                        </div>
                    </div>
                </div>

                <div class="paper-details">
                    <div class="detail-section">
                        <div class="detail-title">🎯 Trading Strategies</div>
                        <div class="detail-content">
                            <ul>
                                {''.join(f'<li>{r}</li>' for r in strategy_reasons[:3]) if strategy_reasons else '<li>No specific strategies identified</li>'}
                            </ul>
                        </div>
                    </div>

                    <div class="detail-section">
                        <div class="detail-title">⚙️ Implementation</div>
                        <div class="detail-content">
                            <ul>
                                {''.join(f'<li>{r}</li>' for r in impl_reasons[:3]) if impl_reasons else '<li>No implementation details</li>'}
                            </ul>
                        </div>
                    </div>

                    <div class="detail-section">
                        <div class="detail-title">📊 Methodology</div>
                        <div class="detail-content">
                            <ul>
                                {''.join(f'<li>{r}</li>' for r in method_reasons[:3]) if method_reasons else '<li>No methodology details</li>'}
                            </ul>
                        </div>
                    </div>

                    <div class="detail-section">
                        <div class="detail-title">🏷️ Keywords</div>
                        <div class="detail-content">
                            <div class="keywords">
                                {''.join(f'<span class="keyword">{kw}</span>' for kw in all_keywords) if all_keywords else '<span class="keyword">No keywords</span>'}
                            </div>
                        </div>
                    </div>
                </div>

                <div class="actions">
                    <button class="btn btn-primary" onclick="openInPreview('{pdf_opener_url}', '{paper_id}')">📄 Open in Preview</button>
                    <button class="btn btn-secondary" onclick="copyPath('{pdf_path}')">📋 Copy Path</button>
                    <code style="font-size: 0.75em; color: #9e9e9e; margin-left: 10px;">{paper_id}</code>
                </div>
            </div>
"""

    # Close HTML with filtering JavaScript
    html += """
        </div>
    </div>

    <script>
        // Open PDF in Preview.app via local Flask server
        function openInPreview(url, paperId) {
            fetch(url)
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        // Show confirmation (PDF is opening in Preview)
                        const notification = document.createElement('div');
                        notification.style.cssText = 'position: fixed; top: 20px; right: 20px; background: #2e7d32; color: #e0e0e0; padding: 15px 20px; border-radius: 6px; z-index: 10000; box-shadow: 0 4px 12px rgba(0,0,0,0.5);';
                        notification.textContent = `✓ Opening ${data.filename} in Preview.app`;
                        document.body.appendChild(notification);
                        setTimeout(() => notification.remove(), 3000);
                    } else {
                        alert('Error: ' + data.error);
                    }
                })
                .catch(error => {
                    // Server not running
                    alert('❌ PDF Opener Server not running!\\n\\n' +
                          'Please start it in Terminal:\\n\\n' +
                          'python3 research_papers/open_pdf_server.py\\n\\n' +
                          'Then try again.');
                });
        }

        // Copy path to clipboard
        function copyPath(path) {
            navigator.clipboard.writeText(path).then(() => {
                alert('✓ Path copied to clipboard:\\n\\n' + path + '\\n\\n' +
                      'To open in Finder:\\n' +
                      'Press Cmd+Shift+G, paste the path, press Enter');
            }).catch(err => {
                // Fallback for older browsers
                const textarea = document.createElement('textarea');
                textarea.value = path;
                document.body.appendChild(textarea);
                textarea.select();
                document.execCommand('copy');
                document.body.removeChild(textarea);
                alert('✓ Path copied:\\n\\n' + path);
            });
        }

        // Search and filter functionality
        const searchInput = document.getElementById('searchInput');
        const minScoreInput = document.getElementById('minScore');
        const implFilter = document.getElementById('implFilter');
        const papers = document.querySelectorAll('.paper');

        function filterPapers() {
            const searchTerm = searchInput.value.toLowerCase();
            const minScore = parseInt(minScoreInput.value) || 0;
            const implValue = implFilter.value;

            papers.forEach(paper => {
                const title = paper.dataset.title;
                const keywords = paper.dataset.keywords;
                const score = parseInt(paper.dataset.score);
                const impl = paper.dataset.impl === 'true';

                const matchesSearch = title.includes(searchTerm) || keywords.includes(searchTerm);
                const matchesScore = score >= minScore;
                const matchesImpl = implValue === 'all' ||
                                   (implValue === 'yes' && impl) ||
                                   (implValue === 'no' && !impl);

                if (matchesSearch && matchesScore && matchesImpl) {
                    paper.style.display = 'block';
                } else {
                    paper.style.display = 'none';
                }
            });
        }

        searchInput.addEventListener('input', filterPapers);
        minScoreInput.addEventListener('input', filterPapers);
        implFilter.addEventListener('change', filterPapers);
    </script>
</body>
</html>
"""

    # Write HTML file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"✓ HTML report generated: {output_path}")
    print(f"  Papers included: {len(papers):,}")
    print(f"  Open with: open {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate HTML viewer for scored papers"
    )
    parser.add_argument(
        "--scores",
        "-s",
        default="paper_scores_v2.json",
        help="Path to paper_scores_v2.json",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="scored_papers.html",
        help="Output HTML file",
    )
    parser.add_argument(
        "--min-tier",
        "-t",
        type=int,
        default=3,
        help="Minimum tier to include (1=must_read, 2=high_value, 3=review)",
    )

    args = parser.parse_args()

    print("📡 Make sure PDF Opener Server is running:")
    print("   python3 research_papers/open_pdf_server.py")
    print()

    generate_html(args.scores, args.output, args.min_tier)


if __name__ == "__main__":
    main()
