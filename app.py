import streamlit as st
import os
from ingest import run_ingest, client
from search import relevance_label, search

st.set_page_config(page_title="Semantic Search Tool", page_icon="🔍", layout="wide")


# --- Sidebar: Document Count Display | re-index button | result count slider, source file filter (multiselect) ---
with st.sidebar:
    st.title("📁 Search Management")

    doc_files = [f for f in os.listdir(os.path.join(os.path.dirname(__file__), "docs")) if f.endswith(('.txt', '.md'))]

    selected_files = st.multiselect(
        "Select specific files to search within",
        options=doc_files,
        key="selected_files"
    )

    st.divider()

    collection = client.get_or_create_collection("knowledge_base")

    if st.button("🔄 Re-index Documents"):
        collection = run_ingest()
        st.success(f"Re-indexed {collection.count()} chunks from {len(set(m['source'] for m in collection.get()['metadatas']))} files")

    
    st.divider()
    col1, col2 = st.columns(2)
    col1.metric("Documents", len(doc_files))
    col2.metric("Chunks", collection.count())
    
    
    st.divider()
    n_results = st.slider("Results to show", 1, 10, 5)

    st.divider()
    threshold = st.slider(
        "Max distance (lower = stricter)",
        0.0, 2.0, 2.0, 0.05,
        help="Only show results with distance <= this value. 2.0 = no filtering. 0.0 = only exact matches."
    )


# --- Main Search Interface ---
st.title("🔍 Semantic Search")
st.write("Search documents by meaning")

# Moving the pending query to the input field if it exists in session state
if "pending_query" in st.session_state:
    st.session_state.query_input = st.session_state.pop("pending_query")

query = st.text_input("Enter your search query", placeholder="How does authentication work?", key="query_input")

# --- Main interface ---
if query and collection.count() > 0:
    results = search(query, top_k=n_results, threshold=threshold, sources=selected_files or None)

    if results:
        st.info(f"Showing {len(results)} of {collection.count()} chunks")

        st.subheader(f"Top {len(results)} Results")

        for i, r in enumerate(results):
            relevance = relevance_label(r["distance"])

            preview_text = r["text"][:50] + ("..." if len(r["text"]) > 50 else "")

            with st.container():
                col_meta, col_score, col_suggest = st.columns([3, 1, 1])
                with col_meta:
                    st.expander(f"{preview_text}").write(r["text"])
                    st.caption(f"📄 {r['source']} — chunk {r['chunk_index']}")

                with col_score:
                    st.write(f"{relevance} (dist: {r['distance']:.3f})")

                with col_suggest:
                    if st.button("💡 Search this chunk", key=f"suggest_{i}"):
                        st.session_state.pending_query = r["text"]
                        st.rerun()
                st.divider()
    else:
        st.warning("No results found - try a different query or clear the filter.")

elif collection.count() == 0:
    st.info("👈 Click '🔄 Re-index Documents' to update the database")