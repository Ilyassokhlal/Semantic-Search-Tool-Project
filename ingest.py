import os
import chromadb

# --- Setting up a persistent ChromaDB client ---
client = chromadb.PersistentClient(path=os.path.join(os.path.dirname(__file__), 'chroma_data'))

# --- Strategy 1: Fixed-size (500 chars, 50 overlap) ---
def fixed_chunks(text, size=500, overlap=50):
    """
    Splits the text into fixed-size chunks with a specified overlap.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        start = end - overlap
        if end == len(text): 
            break
    return [c for c in chunks if c]  # Removing empty chunks

# --- Strategy 2: Paragraph-based ---
def paragraph_chunks(text):
    """
    Splits the text into paragraphs based on double newlines.
    """
    paragraphs = text.strip().split('\n\n')  # Splitting on double newlines
    return [p.strip() for p in paragraphs if p.strip()]


# Importing docs from the /docs directory for processing
def load_and_chunk(chunk_size=500, overlap=50):
    """Load docs, chunk each file, return (documents, metadatas, chunk_ids)"""
    docs_path = os.path.join(os.path.dirname(__file__), 'docs')
    documents = []
    metadatas = []
    chunk_ids = []

    for filename in os.listdir(docs_path):
        if filename.endswith('.txt') or filename.endswith('.md'):
            with open(os.path.join(docs_path, filename), 'r', encoding='utf-8') as f:
                text = f.read()
            for i, chunk in enumerate(fixed_chunks(text, chunk_size, overlap)):
                documents.append(chunk)
                metadatas.append({"source": filename, "chunk_index": i})
                chunk_ids.append(f"{filename}_chunk_{i}")
    
    return documents, metadatas, chunk_ids

# --- Creating a collection for the knowledge base ---
def run_ingest(chunk_size=500, overlap=50, collection_name="knowledge_base"):
    """Ingest documents into a ChromaDB collection with chunking and metadata."""

    documents, metadatas, chunk_ids = load_and_chunk(chunk_size, overlap)
    
    try:   # Deleting the collection if it already exists to avoid duplicates
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    knowledge_base = client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "A knowledge base for various topics."}
    )


    knowledge_base.add(
        documents=documents,
        metadatas=metadatas,
        ids=chunk_ids
    )


    return knowledge_base

if __name__ == "__main__":
    run_ingest()
