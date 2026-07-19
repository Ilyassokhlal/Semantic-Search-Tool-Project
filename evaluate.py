from search import search
from ingest import run_ingest

# --- Test queries with ground truth ---
eval_set = [
    {
        "query": "How do I retrieve rows from a relational database table?",
        "relevant_sources": ["sql.txt"],
    },
    {
        "query": "What HTTP methods does a RESTful API use for CRUD operations?",
        "relevant_sources": ["rest_api.txt"],
    },
    {
        "query": "How are words represented as vectors so that similar meanings are close together?",
        "relevant_sources": ["word_embedding.txt", "vector_database.txt"],
    },
    {
        "query": "Which musicians shaped the history of improvised music in New Orleans?",
        "relevant_sources": ["jazz.txt"],
    },
    {
        "query": "What are the risks of buying and selling stocks within the same day?",
        "relevant_sources": ["day_trading.txt"],
    },
    {
        "query": "How do I control the layout, colors, and fonts of a web page?",
        "relevant_sources": ["css.txt", "html.txt"],
    },
    {
        "query": "What makes a crime film about a mafia family so highly acclaimed?",
        "relevant_sources": ["the_godfather.txt"],
    },
]


def precision_at_k(results, relevant_sources):
    """Fraction of returned chunks that come from a relevant source. Returns 0.0 if no results."""
    if not results:
        return 0.0
    count = sum(1 for r in results if r["source"] in relevant_sources)
    return count / len(results)



def recall_at_k(results, relevant_sources):
    """Fraction of relevant sources that show up at least once in the results. This is because a relevant source may have multiple chunks, but we only care if it appears at all. Returns 0.0 if no relevant sources."""
    if not relevant_sources:
        return 0.0
    seen_sources = set(r["source"] for r in results)
    count = sum(1 for src in relevant_sources if src in seen_sources)
    return count / len(relevant_sources)


def evaluate(collection_name="knowledge_base", top_k=3):
    """Run all eval_set against one collection; print per-query and average precision/recall."""

    total_precision = 0.0
    total_recall = 0.0

    for item in eval_set:
        query = item["query"]
        relevant_sources = item["relevant_sources"]
        results = search(query, top_k=top_k, collection_name=collection_name)
        precision = precision_at_k(results, relevant_sources)
        recall = recall_at_k(results, relevant_sources)
        total_precision += precision
        total_recall += recall
        top_sources = [r["source"] for r in results]
        distances = [round(r["distance"], 2) for r in results]
        print(f"Query: {query}\nPrecision: {precision:.2f}, Recall: {recall:.2f}, Top sources: {top_sources}, Distances: {distances}\n")
    
    avg_precision = total_precision / len(eval_set)
    avg_recall = total_recall / len(eval_set)


    print(f"Average Precision: {avg_precision:.2f}, Average Recall: {avg_recall:.2f}")
    return avg_precision, avg_recall

def experiment():
    """
    Chunking experiment: index the docs at two chunk sizes and
    compare precision/recall on the same eval_set queries.
    """

    # --- Re-index at both sizes ---
    run_ingest(chunk_size= 200, overlap=20, collection_name="chunks_200")  # Ingest with chunk size of 200
    run_ingest(chunk_size= 500, overlap=50, collection_name="chunks_500")  # Ingest with chunk size of 500

    # --- Evaluate both collections ---
    print("\n===== chunks_200 (200 chars, 20 overlap) =====")
    p200, r200 = evaluate(collection_name="chunks_200", top_k=3)

    print("\n===== chunks_500 (500 chars, 50 overlap) =====")
    p500, r500 = evaluate(collection_name="chunks_500", top_k=3)

    # --- Side-by-side summary ---
    print("\n===== Summary =====")
    print(f"chunks_200: Average Precision: {p200:.2f}, Average Recall: {r200:.2f}")
    print(f"chunks_500: Average Precision: {p500:.2f}, Average Recall: {r500:.2f}")

if __name__ == "__main__":
    experiment()