import arxiv
import pandas as pd

def fetch_papers(query: str = "graph neural networks", max_results: int = 20) -> pd.DataFrame:
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []
    for result in search.results():
        papers.append({
            "title": result.title.strip(),
            "abstract": result.summary.replace("\n", " ").strip(),
            "authors": ", ".join(a.name for a in result.authors),
            "year": result.published.year,
            "url": result.entry_id
        })

    df = pd.DataFrame(papers)

    if df.empty:
        raise RuntimeError(f"No papers fetched for query: '{query}'")

    return df
