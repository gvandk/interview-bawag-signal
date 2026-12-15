# ECB Idea Map — How the ECB's Ideas Moved and Connected

An interactive explorer for 30 years of European Central Bank (ECB) Executive Board speeches—turning **7.8 million words** (~520 hours of continuous reading) into an explorable map of shifting priorities, topic connections, and individual policymaker focus.

Built with an offline Python NLP pipeline and a zero-dependency static frontend so reviewers can open and explore the full application directly in any browser without running a backend server.

---

## What the App Does

The interface (`app/index.html`) provides five linked views paired with a year slider, playback animation, and a live evidence panel:

1. **Topic map** — A 2D semantic layout of 22 ECB policy topics grouped into 6 categories. Similar topics sit closer together (positioned via MDS on topic centroid distances); bubble size reflects each topic's share of passages in the selected year. Press **Play** to watch institutional focus shift across crises from 1997 to 2026.
2. **Lifelines** — A chronological heatmap ordering every topic by its peak year, making long-term waves (euro launch → financial & sovereign debt crises → pandemic → energy/inflation → climate, AI, and digital euro) immediately visible.
3. **Year explorer** — Surfaces what grew and shrank most in any year compared to the average of the previous three years (in percentage points).
4. **Speakers** — Compares Executive Board members (with at least 20 solo speeches) against colleagues speaking *in the exact same years*, separating genuine personal focus from era effects. ECB Presidents (Duisenberg, Trichet, Draghi, Lagarde) are marked with a `★`.
5. **Connections** — A 3-year rolling co-occurrence network linking topics that appear together in the same speeches significantly more often than chance (measured via phi correlation). Clicking any line lists every speech connecting both topics, with dual-topic highlighting.

### Traceability & Accessibility
* **Direct evidence on every click:** Clicking any bubble, heatmap cell, bar, or connection link displays the underlying passages in the sidebar with matched **key terms** and the **most semantically relevant sentence** highlighted.
* **Full-speech reader:** Every excerpt includes a **Read whole speech** / **Read in speech** button that lazy-loads the complete cleaned speech in a modal, scrolls straight to the passage, and preserves single- or dual-topic highlighting.
* **Colorblind-safe design:** Uses six distinct hues verified across opacity levels and color-vision deficiencies (deuteranopia, protanopia, tritanopia), paired with solid vs. dashed underline styles for dual-topic text highlights.

---

## Dataset & Cleaning

* **Source:** Official [ECB Speeches Dataset](https://www.ecb.europa.eu/press/key/html/downloads.en.html) (`all_ECB_speeches.csv`), published by the European Central Bank as a pipe-delimited (`|`), UTF-8 CSV.
* **Filtering funnel (`preprocess.py`):**
  * **3,099** raw speech records (`date`, `speakers`, `title`, `subtitle`, `contents`)
  * **2,924** records after dropping empty/PDF-only entries
  * **2,718** English speeches after deterministic language detection (`langdetect`, `seed=0`) sampled from characters `200:1200` to avoid false drops from short non-English opening greetings.

| Metric | Value |
| :--- | :--- |
| Time span | `1997-02-07` to `2026-11-30` (30 calendar years) |
| English speeches | 2,718 (90.6 / year avg; peak 148 in 2017, low 19 in 1997) |
| Unique speakers | 28 (top 5 account for 35.8% of appearances) |
| Total words | 7,800,639 (~520 hours of continuous reading) |
| Words per speech | 2,870 avg · 2,604 median (range: 24 to 19,606) |

* **Text cleaning (`preprocess.py` & `build.py`):**
  * `preprocess.py` removes ~7.4% of raw text noise: speech headers/preambles, post-"Thank you" footnotes and annexes (while keeping Q&A transcripts intact), trailing reference lists, inline academic citations, unpunctuated subheadings, bracketed footnote numbers, and URLs.
  * `build.py` runs an additional opening-passage pass to strip repeated speech titles, speaker bylines, salutations (*"Ladies and gentlemen"*), and courtesy sentences, selectively re-embedding only the modified opening chunks.

---

## Chunking, Embeddings & Signal Processing

1. **Sentence-aligned chunking (`embed.py`):** Each cleaned speech is split into whole-sentence passages of roughly **150 words** (dropping trailing fragments under 20 words), stored in `app/chunks.csv`. Embedding runs in resumable, MD5-fingerprinted batches of 500 passages.
2. **Model selection (`compare.py`):** Two compact sentence-embedding models—`all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`—were benchmarked side-by-side on five central-banking queries (results saved in `comparison.txt`). `BAAI/bge-small-en-v1.5` (used with its retrieval query prefix) produced noticeably sharper domain retrieval and was selected for the build pipeline.
3. **Hybrid topic classification (`build.py`):** Pure embedding similarity can drift on generic central-bank boilerplate, while pure keyword matching misses context. Each passage is therefore assigned to one of **22 curated topics** across 6 groups (plus a hidden `"greetings"` sink to absorb leftover pleasantries) only when **both** conditions hold:
   * Cosine similarity to the topic description is at least **0.63**, **and**
   * The passage contains a topic-specific keyword match (with case-sensitive guards for short acronyms such as `AI`, `PEPP`, `APP`, and `CBDC`).
4. **Spatial map, connections & explainability (`build.py`):**
   * **Map positions:** 2D Multidimensional Scaling (MDS) on pairwise cosine distances between topic embedding centroids, followed by iterative repulsion so bubbles don't overlap.
   * **Connections:** In each 3-year window (`year ± 1`), a speech counts as covering a topic if it has `>= 2` passages on it. Topic pairs co-occurring in `>= 5` speeches are scored with **phi correlation** (`phi > 0.05`, keeping up to 20 links per year).
   * **Speaker baselines:** Each speaker's topic share is compared against colleagues' yearly topic shares weighted by that speaker's own speech distribution across years.
   * **Sentence highlighting:** Sentences within shown evidence passages are embedded against their topic query vector to highlight the single most relevant sentence (`argmax` cosine similarity).
5. **Static delivery:** `build.py` exports `app/data.js` and one lazy-loaded file per speech (`app/speeches/{id}.js`). Because everything loads via plain `<script>` tags, the app opens directly from local disk (`file://`) with no CORS issues, API keys, or server required.

---

## Project Structure

```text
.
├── preprocess.py          # Filter English speeches & clean boilerplate -> clean.csv
├── embed.py               # Chunk speeches & compute sentence embeddings -> app/
├── compare.py             # Benchmark MiniLM vs. BGE-small on sample queries
├── build.py               # Classify topics, compute signals -> app/data.js & app/speeches/
├── data_exploration.ipynb # Original exploratory analysis & cleaning audit notebook
├── comparison.txt         # Side-by-side MiniLM vs. BGE-small retrieval output
├── requirements.txt       # Python dependencies
├── README.md
└── app/
    ├── index.html         # Zero-dependency interactive frontend (open in browser)
    ├── data.js            # Precomputed dataset bundle loaded by index.html
    └── speeches/          # Lazy-loaded cleaned speech transcripts (*.js)
```

---

## How to Run

### Option 1: Open the prebuilt app immediately
If `app/data.js` and `app/speeches/` are already present, simply double-click `app/index.html` to open it in your browser—no build step or local server required.

*(Alternatively, serve it locally with `python -m http.server 8000 --directory app` and visit `http://localhost:8000`.)*

### Option 2: Rebuild everything from scratch

1. **Create a virtual environment and install dependencies** (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Download the raw dataset:**
   Download `all_ECB_speeches.csv` from the [ECB Speeches page](https://www.ecb.europa.eu/press/key/html/downloads.en.html) and place it in the repository root.

3. **Run the pipeline in order:**
   ```bash
   # 1. Filter to English speeches and clean boilerplate -> clean.csv
   python preprocess.py

   # 2. Chunk passages and generate embeddings -> app/chunks.csv, app/embeddings_*.npy
   #    (Resumable: re-running skips already-completed parts)
   python embed.py

   # Optional: compare MiniLM vs. BGE-small retrieval quality
   python compare.py > comparison.txt

   # 3. Classify topics, compute connections/speaker baselines, and export app assets
   python build.py
   ```
   *(Note: `embed.py` runs significantly faster with a CUDA/MPS GPU; on CPU, `bge-small` takes several minutes and saves resumable checkpoints.)*

4. **Start the app:**
   Open `app/index.html` in any modern browser.

---

## Design Trade-offs & Limitations

* **Single-label passages:** Each ~150-word passage is assigned to its single highest-scoring topic. Passages bridging two themes (e.g., energy shocks driving inflation) count toward one topic at the passage level, while multi-topic relationships are captured at the speech level in the **Connections** view.
* **Curated taxonomy vs. unsupervised clustering:** A fixed set of 22 topics was chosen over purely unsupervised clustering so labels stay crisp, interpretable, and stable across 30 years of shifting economic terminology. Topics and keyword rules live in a single block in `build.py` and can be edited and rebuilt in seconds once embeddings are cached.
* **English-only corpus:** Non-English speeches (206 of 2,924 text speeches—mostly German, French, and Spanish) are excluded to keep embeddings and keyword matching consistent.
