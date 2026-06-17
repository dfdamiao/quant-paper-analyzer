"""List recent quantitative-finance papers from arXiv (no API key needed).

    python -m examples.fetch_arxiv

Analyzing a paper with an LLM additionally needs your own provider key; see the
README and paperscope/settings.py.
"""
import arxiv


def main() -> None:
    search = arxiv.Search(
        query="cat:q-fin.TR OR cat:q-fin.PM OR cat:q-fin.ST",
        max_results=8,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    for r in arxiv.Client().results(search):
        print(f"{r.published.date()}  {r.title}")
        print(f"    {r.entry_id}")


if __name__ == "__main__":
    main()
