# 🔍 Semantic Search Tool

A semantic search engine over a 12-document corpus, built with **ChromaDB** and
**Streamlit**. Documents are chunked, embedded, and stored in a persistent vector
database; queries are matched by *meaning*, not keywords — searching
"improvised music in New Orleans" finds the jazz article without the word "jazz"
ever appearing in the query.

## Architecture

```
docs/ (12 .txt files)
   │
   ▼
ingest.py ──► fixed-size chunking (configurable size + overlap)
   │          metadata: {source file, chunk index}
   ▼
ChromaDB (chroma_data/, persistent)
   │          embeddings: all-MiniLM-L6-v2 (Chroma default)
   ▼
search.py ──► top-N query, distance threshold, source filter,
   │          relevance labels, edge-case handling
   ▼
app.py (Streamlit UI)        evaluate.py (precision/recall + chunking experiment)
```

- **`ingest.py`** — loads `docs/`, chunks each file separately (default 500 chars,
  50 overlap), and rebuilds a ChromaDB collection with source/chunk-index metadata.
  Chunking size, overlap, and target collection are all parameters, which is what
  makes the chunking experiment possible.
- **`search.py`** — `search()` returns the top-k chunks as clean dicts
  (text, source, chunk index, distance). Supports a max-distance threshold and a
  source-file filter. Empty queries return `[]`. `relevance_label()` maps distances
  to 🟢/🟡/🔴 indicators (calibrated on observed scores: ≤0.9 strong, ≤1.25 moderate).
- **`app.py`** — the UI. Sidebar: document/chunk metrics, re-index button, results
  slider, distance-threshold slider, source multiselect. Each result shows an
  expandable preview, its source file and chunk index, its score and relevance
  label, plus a "search this chunk" button to pivot the query.
- **`evaluate.py`** — 7 test queries with ground-truth sources; computes
  precision@k and recall@k per query and on average, and runs the chunking
  experiment (`python evaluate.py`).

## Setup

```powershell
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python ingest.py          # build the index (~1 min first run: downloads embedding model)
streamlit run app.py
```

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python ingest.py
streamlit run app.py
```

The app also works before ingesting — it will show an empty collection and
prompt you to click **🔄 Re-index Documents**.

## The corpus

12 Wikipedia article extracts (CC BY-SA 4.0, attribution header in each file):
8 on course topics (Python, SQL, REST, HTML, CSS, word embeddings, vector
databases, prompt engineering) and 4 deliberately off-topic (jazz, *The
Godfather*, Minecraft, day trading). The off-topic docs act as controls: a good
semantic search should never bleed between "SQL queries" and "day trading."

## Evaluation

Ground truth is defined at the **source-file level**: for each test query we
list which file(s) a correct result must come from. Metrics at k=3:

- **precision@3** — fraction of returned chunks from a relevant source
- **recall@3** — fraction of relevant sources appearing at least once in the top 3

Baseline (500-char chunks): **precision 1.00, recall 0.86** — every returned
chunk came from a correct source; the only recall losses were multi-source
queries where one strong document filled all three result slots.

## Chunking experiment

**Method:** the same 12 documents were indexed twice — 200 chars / 20 overlap
(`chunks_200`) and 500 chars / 50 overlap (`chunks_500`) — and the same 7 test
queries were run against both (`python evaluate.py`).

**Results:**

| Configuration | Avg precision@3 | Avg recall@3 |
|---|---|---|
| 200 chars / 20 overlap | 1.00 | **0.93** |
| 500 chars / 50 overlap | 1.00 | 0.86 |

**Findings.** Precision was perfect at both sizes — with a corpus this topically
separated, no query ever pulled a wrong document. The entire difference is one
multi-source query ("How do I control the layout, colors, and fonts of a web
page?", relevant: `css.txt` **and** `html.txt`):

- at 500 chars, `css.txt` chunks swept all three slots → recall 0.5
- at 200 chars, an `html.txt` chunk broke into the top 3 → recall 1.0

**Why:** smaller chunks are more topically focused. A 200-char chunk about page
styling from the HTML article competes on exactly that topic, while a 500-char
chunk dilutes the same content with surrounding material — so the second-best
source gets crowded out by the dominant one. Notably, chunk size did *not* fix
the other multi-source query (word embeddings vs. vector databases stayed at
0.5 recall in both configurations): smaller chunks help marginal cases, not
genuinely dominated ones.

**Conclusion:** 200-char chunks measured slightly better, but the margin is one
query, and 500-char chunks return far more readable context per result in the
UI. This project keeps **500/50 as the default** and treats chunk size as a
tunable parameter — for a retrieval pipeline feeding an LLM (where the model,
not a human, reads the chunks), the smaller size would be the better pick.