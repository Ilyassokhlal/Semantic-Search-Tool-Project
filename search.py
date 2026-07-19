from ingest import client

def relevance_label(distance):
    """
    Mapping a distance score to a user-friendly relevance label
    """
    if distance <= 0.9:
        return "🟢 Strong"
    elif distance <= 1.25:
        return "🟡 Moderate"
    else:
        return "🔴 Weak"

def search(query, top_k=3, threshold=None, sources=None, collection_name="knowledge_base"):
    """
    Search the knowledge base for the top-k most relevant chunks to the query.
    Returns a list of (text, source, chunk_index, distance) dicts for results above the similarity threshold.
    """

    # If the query is empty or only whitespace, return an empty list
    if not query or not query.strip():
        return []

    # Filter by sources if provided
    where = {"source": {"$in": sources}} if sources else None

    res = client.get_collection(collection_name).query(query_texts=[query], n_results=top_k, where=where)

    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if threshold is None or dist <= threshold:
            results.append({
                "text": doc,
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "distance": dist
            })

    return results