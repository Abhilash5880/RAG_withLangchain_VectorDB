## What is LangChain and LangGraph?
**LangChain** provides the standardized building blocks and linear pipelines, while **LangGraph** provides the stateful control plane for loops, branching, and autonomous agents.

---

### 1. What They Are & Their General Use

* **LangChain (The Component & Linear Pipeline Library):**
* **What it is:** An open-source integration framework that gives you a uniform interface across 600+ LLMs, embedding models, document loaders, text splitters, and vector databases. That is why switching from `ChatOpenAI` to `ChatGoogleGenerativeAI` in your `main.py` only required changing one import and class name while keeping `.invoke()` identical.
* **General use:** Ideal for **predictable, forward-moving pipelines** (`Step A → Step B → Step C`)—such as summarizing documents, extracting structured JSON from text, or running a straightforward question-answering chain.


* **LangGraph (The Stateful Graph & Agent Orchestrator):**
* **What it is:** An orchestration framework built on top of LangChain that models your application as a **directed state machine** (made of **State**, **Nodes**, and **Conditional Edges**) rather than a one-way pipe.
* **General use:** Essential whenever an AI workflow needs **cycles (loops), conditional routing, shared memory (`State`), or persistence/checkpoints**—such as multi-agent collaboration, self-correcting code/research agents, or workflows that pause for human approval (`interrupt()`) and resume later.



---

### 2. How Both Are Used Specifically in Your RAG Course

In a production RAG architecture, **LangChain handles the data ingestion and basic retrieval pipeline, while LangGraph upgrades retrieval into an intelligent, self-correcting loop:**

| Layer in Your Project | Framework Used | What It Actually Does |
| --- | --- | --- |
| **Document Ingestion & Parsing** | **LangChain** (`langchain_community`, `langchain_text_splitters`) | Standardizes loading PDFs (`PyPDFLoader`), text files (`TextLoader`), and web pages into unified `Document(page_content, metadata)` objects, then splits them into chunks.

 |
| **Embeddings & Vector Store** | **LangChain** (`langchain_google_genai`, `pgvector`) | Converts chunks into vectors and exposes your database as a standard `.as_retriever()` tool. |
| **Basic (Naive) RAG** | **LangChain** (LCEL Chains) | Runs a linear one-shot pipe: `Query → Retrieve top-k chunks → Stuff into prompt → Generate answer`. Works when the first retrieval hits the right data, but hallucinates or fails if the retrieved chunks are irrelevant. |
| **Agentic / Self-Correcting RAG** | **LangGraph** (`StateGraph`, `Nodes`, `Conditional Edges`) | Turns retrieval into a decision loop:<br>

<br>1. **Router Node:** Decides whether the query even needs a vector DB search or can be answered directly.<br>
<br>2. **Grader Node:** Inspects the retrieved chunks to check if they actually answer the question.<br>
<br>3. **Conditional Edge (Loop):** If the chunks are irrelevant, routes backward to a **Query Rewrite Node** to rephrase the search and retry—only moving to the **Generate Answer Node** once grounded context is confirmed. |

In short: right now in `document_loaders.py`, you are building the **LangChain** foundation (turning raw files into clean `Document` objects). Later in the course, you will wrap those LangChain retrievers inside **LangGraph** nodes so your RAG system can grade its own search results, rewrite bad queries, and loop until it finds the right context.

## What is the use of uv?

In a multi-library RAG project, **`uv` acts as a unified, ultra-fast project manager** that replaces `pip`, `venv`, `requirements.txt`, and `pyenv` with a single tool.

Specifically, here is why the instructor uses it for this course:

* **Solves AI Dependency Hell (10–100x Faster):** Production RAG stacks combine fast-moving libraries (`langchain`, `langgraph`, `pgvector`, `fastapi`, `pydantic`, embedding models) whose sub-dependencies frequently clash. Unlike `pip`—which installs packages sequentially and can leave broken version conflicts—`uv` is written in Rust and resolves the entire dependency graph upfront in seconds.
* **Zero-Friction Virtual Environments (`.venv`):** Every `uv add` or `uv run` automatically creates and uses a project-isolated `.venv` folder. You never pollute your system Python or manually run `activate` scripts before executing code.
* **True Cross-Platform Reproducibility (`pyproject.toml` + `uv.lock`):** When you run `uv add`, it records your high-level packages in `pyproject.toml` and pins the exact versions and hashes of every nested sub-dependency in `uv.lock`. If you push your RAG project to GitHub and deploy it to a Linux server or Docker container later, running `uv sync` recreates the exact same environment without "works on my machine" crashes.
* **Automatic Python Version Pinning (`.python-version`):** ML and vector libraries often lag behind the newest Python release. `uv` locks the project to a compatible Python version (via `.python-version`) and can download/manage that exact interpreter automatically if your machine doesn't have it.

### Workflow Comparison

| Task | Traditional `pip` + `venv` | `uv` Workflow |
| --- | --- | --- |
| **Start project** | `mkdir app && cd app && python -m venv .venv` | `uv init` |
| **Activate env** | `source .venv/bin/activate` (every terminal session) | Not required (`uv run` handles it automatically) |
| **Install library** | `pip install langchain` + manually update `requirements.txt` | `uv add langchain` (installs + updates `pyproject.toml` & `uv.lock`) |
| **Run script** | `python main.py` (fails if you forgot to activate `.venv`) | `uv run main.py` |
| **Clone & setup repo** | `python -m venv .venv` + `pip install -r requirements.txt` | `uv sync` |

![alt text](docs/image.png)

![alt text](docs/image-1.png)

![alt text](docs/image-2.png)

![alt text](docs/image-3.png)

![alt text](docs/image-4.png)

![alt text](docs/image-5.png)

![alt text](docs/image-6.png)

## What is Chroma DB? How is it useful in this RAG model?
**Chroma** is an open-source **embedding (vector) database** designed specifically for AI and LLM applications. Instead of searching only for exact keyword matches like a traditional SQL table, Chroma stores your text chunks alongside numerical vector **embeddings**—arrays of numbers that capture semantic meaning—and retrieves chunks whose meanings are closest to a user's query.

### How Chroma Works Under the Hood

* **Collections:** Similar to a table in a relational database, Chroma organizes data into **collections** (e.g., a collection for course notes, a collection for PDFs).
* **Documents + Embeddings + Metadata:** For each chunk you add, Chroma stores the original text (`documents`), its vector representation (`embeddings`), and key-value tags (`metadata`, such as source filename, page number, or topic).
* **Similarity Search:** When you query Chroma with a question, your query is embedded into the same vector space, and Chroma finds the nearest vectors (using distance metrics like cosine similarity or L2) and returns the matching chunks.

---

### How It Is Useful in Your Case (Your Course & RAG Build)

1. **Fast Local Prototyping Without Cloud Setup:** Right now on your Windows machine (`F:\coding\Projects\RAG_langchain_vecDB`), you don't need to spin up a remote database server or manage cloud credentials just to test document loading, chunking strategies, and retrieval quality. Chroma can run in-memory or persist directly to a local folder on disk (e.g., `./chroma_db`)—great when pairing with your free Gemini API setup.
2. **Smooth LangChain Integration:** Once you split your loaded documents (`TextLoader`, `PyPDFLoader`) into chunks, you can wrap Chroma as a LangChain vector store and expose it via `.as_retriever()` inside chains or **LangGraph** nodes without rewriting retrieval logic when you later swap components.
3. **Metadata Filtering for Precision:** Attaching metadata (like document name or section) lets you filter searches before or alongside vector similarity—helpful if you test on multi-document sets or your own resume/notes so answers stay grounded in the right source.
4. **Stepping Stone to Production Vector Stores:** Chroma is ideal for learning vector indexing, chunking trade-offs, and retrieval evaluation quickly. Later—when you move into full production deployment, multi-user concurrency, or larger-scale datasets (as covered in production RAG architectures and PostgreSQL/pgvector workflows)—you'll already understand the core concepts of embeddings, similarity search, and metadata filtering that carry over directly.

### Quick Setup Note (Using `uv`)

When the course reaches the Chroma lesson, install it into your `.venv` with `uv add chromadb langchain-chroma` (matching your embedding provider—such as Google's embedding model with `langchain-google-genai`) rather than `pip install`.

![alt text](docs/image-7.png)

### Flow of a RAG Query with Chroma DB
1) The user submits a query (e.g., "What is LangChain?").
2) The application generates an embedding for that query using a same neural network or a similar model.
- This embedding tranforms the query into a format suitable for Chroma DB for processing.
3) The query embedding is compared with existing embeddings in the Chroma DB collection to find the most semantically similar chunks.
4) The top-k most relevant chunks are retrieved and passed to the LLM for generating a response.

### Why 90% RAG model fail in production?
![alt text](docs/image-8.png)

1) Bad Chunking: If the text is split into chunks that are too small or too large, the model may not have enough context to generate accurate answers. For example, if a chunk contains only a single sentence, the model may not understand the broader context of the document.
![alt text](docs/image-9.png)

![alt text](docs/image-10.png)

![alt text](docs/image-11.png)

![alt text](docs/image-12.png)

###

**BM25** (short for **Best Matching 25**) is a classic, high-performing **lexical (keyword-based) ranking algorithm** used in information retrieval and search engines. Rather than turning text into dense semantic vectors like an embedding model does, BM25 scores documents based on exact word matches, how often a term appears, and how rare that term is across your corpus.

---

## What is BM25? How it works? How is it useful for RAG models?

Given a user query $Q = \{q_1, q_2, \dots, q_n\}$ and a document (or chunk) $D$, BM25 calculates a relevance score by combining three core signals:

1. **Term Frequency (TF) with Saturation ($k_1$):**
* The more times a query word appears in a chunk, the more relevant that chunk likely is—*up to a point*.
* Unlike raw TF (or classic TF-IDF), BM25 applies **diminishing returns** controlled by parameter $k_1$ (typically `1.2` to `2.0`). Mentioning a keyword 20 times doesn't make a chunk 10× better than mentioning it 3 times; it prevents keyword stuffing and long-document bias.


2. **Inverse Document Frequency (IDF):**
* Common words (like `"the"`, `"model"`, or `"system"`) carry low weight because they show up everywhere.
* Rare, specific terms (like `"WinError 32"`, `"HNSW"`, `"k_1"`, or a specific class name or error code) get a high boost when matched.


3. **Document Length Normalization ($b$):**
* Parameter $b$ (typically `0.75`) compares a chunk's length against the average chunk length across the corpus (`avgdl`).
* A single match inside a short, focused chunk counts for more than a single match buried inside a massive chunk.



A standard formulation of the BM25 score for document $D$ and query $Q$ is:

$$\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{\vert{}D\vert{}}{\text{avgdl}}\right)}$$

where $f(q_i, D)$ is the frequency of term $q_i$ in document $D$, $\vert{}D\vert{}$ is the document's length, and $\text{avgdl}$ is the average document length across the collection.

---

### Why BM25 Is Useful in RAG Models

Pure vector search (dense embeddings + Chroma) excels at **semantic/conceptual matching**—for example, matching *"How do I stop Chroma from locking temp files on Windows?"* to a chunk about file handles even without exact word overlap. However, dense embeddings have blind spots that BM25 covers well:

* **Exact identifiers, error codes, and technical terms:** Embeddings can blur together similar-sounding APIs, model names, versions, flags, or error codes (e.g., `WinError 32` vs. `WinError 5`, or `gemini-embedding-001` vs. another model name). BM25 nails exact token matches.
* **No embedding API calls or latency for indexing:** BM25 builds an inverted index locally from tokens—meaning zero embedding quota/rate-limit usage and instant indexing when experimenting with chunk sizes on large PDFs.
* **Strong baseline & domain shift resilience:** Because it doesn't rely on neural representations trained on general internet text, BM25 stays reliable on niche acronyms, internal IDs, or specialized jargon.

---

### Where BM25 Fits in Production RAG: Hybrid Search

In production RAG systems, BM25 rarely replaces vector search—instead, they are paired in **Hybrid Search**:

1. **Parallel Retrieval:** Run a **BM25 retriever** (keyword/lexical) and a **vector retriever** (semantic, e.g., Chroma) on the same chunks.
2. **Rank Fusion (e.g., Reciprocal Rank Fusion / RRF):** Merge and re-rank the two candidate lists so chunks that rank high in *either* or *both* rise to the top.
3. **Optional Reranking:** Pass the fused top-$N$ chunks to a cross-encoder reranker before feeding the final context into your LLM prompt.

![alt text](docs/image-13.png)

![alt text](docs/image-14.png)

![alt text](docs/image-15.png)

![alt text](docs/image-16.png)

```python
# create vector retriever
vector_retriiver = vectorstore.as_retriever(
    search_kwargs={"k": 5}, #return top 5
)
print("Vector retriever created.")

# create BM25 retriever
bm25_retriever = BM25Retriever.from_documents(
    documents,
    k=5,  # return top 5
)
print("BM25 retriever created.")

# combine with ensembleRetriever object
ensemble_retriever = BM25Retriever.combine_retrievers(
    retrievers=[vector_retriiver, bm25_retriever],  
    weights=[0.5, 0.5],  # equal weights for both retrievers
)
print('Hybrid retriever ready')
```

![alt text](docs/image-17.png)

![alt text](docs/image-18.png)

![alt text](docs/image-19.png)

![alt text](docs/image-20.png)

![alt text](docs/image-21.png)

![alt text](docs/image-22.png)

![alt text](docs/image-23.png)

![alt text](docs/image-24.png)

![alt text](docs/image-25.png)

#### <b>HNSW (Hierarchical Navigable Small World):</b> is a graph-based algorithm for approximate nearest neighbor search in high-dimensional spaces. It is widely used in vector databases like Chroma to efficiently retrieve similar vectors (embeddings) from large datasets.

![alt text](docs/image-26.png)

![alt text](docs/image-27.png)

#### Setting up m and ef
![alt text](docs/image-28.png)

### SCALING: 
![ ](docs/image-29.png)

![alt text](docs/image-30.png)

In this diagram, **Pinecone** and **pgvector** represent two contrasting production vector-storage strategies—**managed/serverless** vs. **self-hosted (inside PostgreSQL)**—once you move beyond local prototyping with tools like Chroma.

---

### 1. What They Are

* **Pinecone (Managed Vector Database):** A cloud-hosted, serverless vector database built specifically for high-scale vector similarity search and retrieval. You send vectors and metadata over an API, and Pinecone handles infrastructure, scaling, and indexing automatically.
* **pgvector (PostgreSQL Extension):** An open-source extension for PostgreSQL that adds a `vector` data type and similarity search/indexing (such as HNSW and IVFFlat) directly into an existing Postgres database.

---

### 2. How the Diagram Compares Them

| Factor | Managed (**Pinecone**) | Self-Hosted (**pgvector**) |
| --- | --- | --- |
| **Scaling** | Automatic | You manage |
| **Ops burden** | Zero / minimal | Significant (DB tuning, backups, capacity)
 |
| **Cost at scale** | Higher at large scale / heavy query & storage volume | Lower infrastructure cost at scale (shares existing Postgres) |
| **Control** | Limited to managed service features | Full control over database, queries, and joins |

The decision tree at the bottom summarizes the practical rule of thumb:

* **Under ~1M vectors:** A single `pgvector` setup is usually plenty (especially if you already use Postgres).


* **Above ~1M vectors with no DevOps team:** **Pinecone** saves operational overhead.


* **Above ~1M vectors with a DevOps team where cost is the top priority:** **Self-hosted `pgvector**` often wins economically.


* **Above ~1M vectors with a DevOps team where convenience beats cost optimization:** **Pinecone**.



---

### 3. Why This Matters for this RAG Course & Project

Right now we're running local/ephemeral Chroma instances in Python (`uv` + `langchain-chroma`) to learn chunking, embeddings, retrieval, and hybrid search. Understanding **Pinecone vs. pgvector** matters for two reasons:

1. **Architecture & System Design Decisions:** In real apps, vector search rarely exists in isolation. `pgvector` shines when your app already stores users, permissions, or business records in Postgres and you want relational joins/filtering alongside vector search in one database. Pinecone shines when you want fast setup, serverless scaling, and zero database ops.
2. **Portfolio & Resume Value:** Being able to explain *why* you chose a lightweight local store for prototyping versus `pgvector` (single-stack relational + vector) or Pinecone (managed scale with zero ops) shows production awareness—not just wiring up a demo chain.

### COSTING
![alt text](docs/image-31.png)

![alt text](docs/image-32.png)

![alt text](docs/image-33.png)

```python
response = client.embeddings.create
(
    model="gemini-embedding-001",
    input="Your text to embed here"
    dimensions=512 #reduced from 1536
)
```
![alt text](docs/image-34.png)

![alt text](docs/image-35.png)

![alt text](docs/image-36.png)

![alt text](docs/image-37.png)

![alt text](docs/image-38.png)

![alt text](docs/image-39.png)

![alt text](docs/image-40.png)

![alt text](docs/image-41.png)

![alt text](docs/image-42.png)

![alt text](docs/image-43.png)

![alt text](docs/image-45.png)

## LATE CHUNKING
============================================================

### Preserving document context in chunk embeddings
### THE PROBLEM: Early Chunking Loses Context
============================================================

Original document is about Steve Jobs.

After early chunking:
------------------------------------------------------------

Chunk 1:
  "Steve Jobs was born in San Francisco in 1955. He was adopted
    by Paul and Cla..."
  Contains 'Steve Jobs': Yes
  Pronoun 'he' count: 1

Chunk 2:
  "He co-founded Apple Computer in 1976 with Steve Wozniak.
    The company started..."
  Contains 'Steve Jobs': NO - Just pronouns!
  Pronoun 'he' count: 3

Chunk 3:
  "He then founded NeXT Computer and acquired Pixar Animation Studios.
    These ve..."
  Contains 'Steve Jobs': NO - Just pronouns!
  Pronoun 'he' count: 0

Chunk 4:
  "He returned to Apple in 1997 and transformed it into one of the
    most valuabl..."
  Contains 'Steve Jobs': NO - Just pronouns!
  Pronoun 'he' count: 1

------------------------------------------------------------
THE PROBLEM:
------------------------------------------------------------

    Chunks 2, 3, 4 only contain "he" - no "Steve Jobs"!

    When embedding these chunks separately:
    - Query: "What companies did Steve Jobs found?"
    - Chunk 2 mentions "co-founded Apple" but says "He co-founded"
    - Embedding of "He co-founded" won't match "Steve Jobs founded"

    The pronoun "he" loses its referent when chunked separately.
    



### EARLY vs LATE CHUNKING


    EARLY CHUNKING (Traditional):
    ┌─────────────────────────────────────────────────────────┐
    │                    Full Document                        │
    └─────────────────────────────────────────────────────────┘
                              │
                         [Split Text]
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
         ┌─────────┐    ┌─────────┐    ┌─────────┐
         │ Chunk 1 │    │ Chunk 2 │    │ Chunk 3 │
         └────┬────┘    └────┬────┘    └────┬────┘
              │              │              │
         [Embed]        [Embed]        [Embed]
              │              │              │
              ▼              ▼              ▼
         ┌─────────┐    ┌─────────┐    ┌─────────┐
         │Vector 1 │    │Vector 2 │    │Vector 3 │
         └─────────┘    └─────────┘    └─────────┘

    Each chunk embedded INDEPENDENTLY - no cross-chunk context!

    ═══════════════════════════════════════════════════════════

    LATE CHUNKING (Context-Preserving):
    ┌─────────────────────────────────────────────────────────┐
    │                    Full Document                        │
    └─────────────────────────────────────────────────────────┘
                              │
                    [Embed FULL Document]
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────┐
    │            Full Document Token Embeddings               │
    │   [tok1] [tok2] [tok3] ... [tok_n]                     │
    │   Each token has FULL document context via attention    │
    └─────────────────────────────────────────────────────────┘
                              │
                    [Split Embeddings by Position]
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
         ┌─────────┐    ┌─────────┐    ┌─────────┐
         │Vector 1 │    │Vector 2 │    │Vector 3 │
         │(pooled) │    │(pooled) │    │(pooled) │
         └─────────┘    └─────────┘    └─────────┘

    Each chunk vector KNOWS about the whole document!
    "He" in chunk 2 is embedded with knowledge that "He" = "Steve Jobs"
    

### LATE CHUNKING SIMULATION


Query: "What company did Steve Jobs found?"

--- EARLY CHUNKING APPROACH ---
Chunk 2 (standalone): "He co-founded Apple Computer in 1976 with Steve Wo..."
Similarity with query: 0.6993

--- LATE CHUNKING SIMULATION ---
Chunk 2 (with context): "[Context: This is about Steve Jobs, founder of Apple] He co-..."
Similarity with query: 0.7327

Improvement: 4.8%

------------------------------------------------------------
NOTE: This is a SIMULATION using context prepending.
True late chunking uses token-level embeddings from
models like Jina that support this natively.


### PRACTICAL IMPLEMENTATION OPTIONS

    OPTION 1: Jina Embeddings (Native Late Chunking Support)
    ─────────────────────────────────────────────────────────
```python
    from langchain_community.embeddings import JinaEmbeddings

    embeddings = JinaEmbeddings(
        model_name="jina-embeddings-v3",
        late_chunking=True  # Enable late chunking
    )
 ```
    Pros: Native support, best quality
    Cons: Different model, may need API key


    OPTION 2: Contextual Retrieval (Previous Lesson)
    ─────────────────────────────────────────────────────────
```python
    # Prepend LLM-generated context to each chunk
    context = generate_context(chunk, full_document)
    contextualized_chunk = f"{context} {chunk}"
    embedding = embeddings.embed_query(contextualized_chunk)
```
    Pros: Works with any embedding model
    Cons: Added LLM cost at indexing time


    OPTION 3: Parent Document Retriever
    ─────────────────────────────────────────────────────────
```python
    from langchain.retrievers import ParentDocumentRetriever

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter
    )
```
    Pros: Returns full context at retrieval time
    Cons: Doesn't improve embedding quality


    OPTION 4: Overlap + Summary Headers
    ─────────────────────────────────────────────────────────
```python
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100  # Overlap captures some context
    )

    # Add document summary to each chunk
    for chunk in chunks:
        chunk.page_content = f"[From: {doc_title}] {chunk.page_content}"
```
    Pros: Simple, no extra cost
    Cons: Limited context preservation


    RECOMMENDATION:
    ─────────────────────────────────────────────────────────
    1. Start with Contextual Retrieval (Lesson 6.2)
    2. If using Jina, enable native late chunking
    3. Combine with Parent Document Retriever for best results
    4. Always use meaningful chunk overlap (10-20%)
    

### CHUNKING APPROACHES COMPARISON


    ┌───────────────────┬────────────────────┬─────────────────────┐
    │ Approach          │ Context Quality    │ Implementation Cost │
    ├───────────────────┼────────────────────┼─────────────────────┤
    │ Early Chunking    │ ★☆☆ Poor           │ ★★★ Free         │
    │ (Traditional)     │ Pronouns orphaned  │ Standard approach   │
    ├───────────────────┼────────────────────┼─────────────────────┤
    │ Overlapping       │ ★★☆ Better         │ ★★★ Free         │
    │ Chunks            │ Some context kept  │ Just config change  │
    ├───────────────────┼────────────────────┼─────────────────────┤
    │ Contextual        │ ★★★ Excellent      │ ★★☆ LLM cost     │
    │ Retrieval         │ LLM adds context   │ ~$0.01/doc          │
    ├───────────────────┼────────────────────┼─────────────────────┤
    │ Late Chunking     │ ★★★ Excellent      │ ★★☆ Special model│
    │ (Native)          │ Full doc context   │ Jina or similar     │
    ├───────────────────┼────────────────────┼─────────────────────┤
    │ Parent-Child      │ ★★★ Excellent      │ ★★☆ Extra storage│
    │ Retriever         │ Returns parent doc │ 2x vector store     │
    └───────────────────┴────────────────────┴─────────────────────┘

    ACCURACY IMPROVEMENTS (vs Traditional Chunking):
    - Overlapping chunks: +3-5%
    - Contextual Retrieval: +15-20%
    - Late Chunking: +10-12%
    - Combined approaches: +25-30%
    
### KEY TAKEAWAYS

    1. Early chunking loses pronoun references ("he", "the company")
    2. Late chunking embeds full document, then splits embeddings
    3. Each chunk embedding "knows" about the whole document
    4. 10-12% accuracy improvement on retrieval tasks
    5. Options: Jina native, Contextual Retrieval, Parent-Child
    6. Combine multiple approaches for best results

![alt text](docs/image-46.png)

### RAG that thinks, evaluates, and retries!

## AGENTIC RAG GRAPH STRUCTURE


    ┌─────────────────────────────────────────────────────────────┐
    │                      START                                  │
    └─────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │    RETRIEVE     │
                    │  (get docs from │
                    │   vectorstore)  │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │     GRADE       │
                    │ (LLM evaluates  │
                    │   relevance)    │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
     (low relevance,   (good relevance)  (no docs,
      can retry)                         out of retries)
              │              │              │
              ▼              ▼              ▼
    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
    │   REWRITE   │  │  GENERATE   │  │  FALLBACK   │
    │ (improve    │  │  (create    │  │  (graceful  │
    │   query)    │  │   answer)   │  │   failure)  │
    └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
           │                │                │
           │                ▼                ▼
           │         ┌─────────────────────────┐
           │         │          END            │
           │         └─────────────────────────┘
           │
           └──────────► (back to RETRIEVE)

    KEY INSIGHT: The loop between REWRITE → RETRIEVE → GRADE
    allows the system to self-correct and improve retrieval!
    

## AGENTIC RAG DEMO

### QUERY: How do I install LangGraph?

[RETRIEVE] Searching for: 'How do I install LangGraph?'
[RETRIEVE] Found 3 documents
  1. langgraph_install.md: 
            To install LangGraph, use pip: pip in...
  2. langgraph_install.md: 
            To install LangGraph, use pip: pip in...
  3. langgraph_docs.md: 
            LangGraph is a library for building s...

[GRADE] Evaluating 3 documents for relevance...
  request = self._build_request_config(
  - langgraph_install.md: 1.00 (raw='1.0')
  - langgraph_install.md: 1.00 (raw='1.0')
  - langgraph_docs.md: 0.00 (raw='0.0'))

[GRADE] Average relevance: 0.67

[GRADE] Keeping 2/3 documents

[ROUTER] Evaluating: score=0.67, retries=0/2, docs=2
[ROUTER] -> GENERATE (good relevance)

[GENERATE] Creating answer from 2 documents...
[GENERATE] Answer generated

### FINAL ANSWER:
------------------------------------------------------------
To install LangGraph, use pip with the following command: `pip install langgraph>=1.1.0` (Source: langgraph_install.md).

## KEY TAKEAWAYS

    1. Traditional RAG is one-shot: retrieve → generate
    2. Agentic RAG adds evaluation and retry loops
    3. LangGraph StateGraph enables cyclic workflows
    4. Key pattern: retrieve → grade → [rewrite if needed] → generate
    5. Graceful fallback when retrieval fails completely
    6. This is THE production RAG pattern for 2026

    WHEN TO USE AGENTIC RAG:
    - Complex queries that might need reformulation
    - High-stakes applications where answer quality matters
    - When you have diverse document types
    - User-facing applications (vs batch processing)

![alt text](docs/image-47.png)

![alt text](docs/image-48.png)

Whereas **traditional RAG** matches isolated chunks by vector similarity and **agentic RAG** adds a loop to grade, rewrite, and retry those lookups, **Graph RAG** changes the *data structure and retrieval mechanism* itself: it indexes entities and relationships as a graph so you can traverse multi-hop connections and corpus-wide themes.

### Core Differences

| Dimension | Traditional RAG | Agentic RAG | Graph RAG |
| --- | --- | --- | --- |
| **Primary store** | Flat chunks + vector index | Same (often + tools/APIs/SQL) | Entities, relations, communities + vector/text index |
| **Retrieval unit** | Top-$k$ nearest chunks | Iterative/rewritten/routed lookups | Subgraphs, multi-hop paths, community summaries |
| **Control flow** | One-shot (`retrieve -> generate`) | Cyclic (`grade -> rewrite/retry -> generate`) | Traversal/expansion (can also be wrapped in an agent loop) |
| **Strongest at** | Direct factoid & passage lookup | Ambiguous queries, noisy docs, fallbacks | Cross-document links, "how X affects Y," global synthesis |

### What Graph RAG Actually Adds

* **Multi-hop reasoning:** A vector search might miss two chunks that never share phrasing—for example, linking a policy change to an upstream service and a downstream client—whereas graph traversal follows explicit edges between them.
* **Global / thematic synthesis:** Community summaries (the classic hierarchical GraphRAG pattern) let you answer corpus-wide questions like *"What are the main failure modes across all runbooks?"* without relying on a single top-$k$ window.
* **Provenance & disambiguation:** Typed nodes and edges make it easier to separate similarly named entities and trace *why* two facts connect.

### Trade-Offs vs. Your Current Stack

* **Indexing & maintenance cost:** Extracting entities/relations (often with LLMs) and keeping graph edges synced with edits is much heavier than chunking + embedding.
* **Latency & token overhead:** Graph construction and multi-hop expansion can bloat prompts if you pull whole neighborhoods unpruned.
* **Orthogonal to agentic RAG:** They aren't mutually exclusive—in LangGraph you can keep your `grade_documents` / retry router and swap or augment the retriever with a graph/hybrid store (which fits cleanly alongside the Chroma/embedding work you've already been benchmarking).

## GRAPHRAG ARCHITECTURE

    ┌─────────────────────────────────────────────────────────────┐
    │                    INDEXING PHASE                           │
    └─────────────────────────────────────────────────────────────┘

    Documents           LLM Extraction          Knowledge Graph
    ┌─────────┐        ┌─────────────┐         ┌─────────────┐
    │  Doc 1  │───────▶│  Extract    │────────▶│   Entities  │
    │  Doc 2  │        │  Entities & │         │      +      │
    │  Doc 3  │        │  Relations  │         │ Relationships│
    └─────────┘        └─────────────┘         └─────────────┘
                              │
                              ▼
                       ┌─────────────┐
                       │  Community  │  (Group related entities)
                       │  Detection  │
                       └─────────────┘
                              │
                              ▼
                       ┌─────────────┐
                       │  Generate   │  (LLM summarizes each community)
                       │  Summaries  │
                       └─────────────┘


    ┌─────────────────────────────────────────────────────────────┐
    │                    QUERY PHASE                              │
    └─────────────────────────────────────────────────────────────┘

    User Query             Processing              Response
    ┌─────────┐        ┌─────────────┐         ┌─────────────┐
    │ "Who    │───────▶│ 1. Identify │────────▶│  "Mike and  │
    │ works   │        │    entities │         │   Lisa work │
    │ with    │        │ 2. Traverse │         │   in the    │
    │ CEO's   │        │    graph    │         │   Executive │
    │ asst?"  │        │ 3. Generate │         │   Dept..."  │
    └─────────┘        └─────────────┘         └─────────────┘


    TWO QUERY MODES:

    LOCAL SEARCH (Multi-hop reasoning):
    - Identify entities in query
    - Traverse relationships to find answers
    - Good for: specific questions about connections

    GLOBAL SEARCH (Holistic understanding):
    - Use community summaries
    - Aggregate knowledge across documents
    - Good for: "What are the main themes?" type questions
    
### IMPLEMENTATION OPTIONS


    OPTION 1: Microsoft GraphRAG (Recommended for Full Implementation)
    ─────────────────────────────────────────────────────────────────
```bash
    pip install graphrag

    # Index documents
    graphrag index --root ./my_docs

    # Query
    graphrag query --method local "Who works with the CEO?"
    graphrag query --method global "What are the main themes?"
```
    Pros: Full-featured, well-documented, production-ready
    Cons: Heavy, requires significant compute for indexing


    OPTION 2: LangGraph + Neo4j (Custom Implementation)
    ─────────────────────────────────────────────────────────────────
 ```python
    from langchain_community.graphs import Neo4jGraph
    from langchain.chains import GraphCypherQAChain

    graph = Neo4jGraph(url="bolt://localhost:7687")

    chain = GraphCypherQAChain.from_llm(
        llm=ChatOpenAI(),
        graph=graph,
        verbose=True
    )
    result = chain.invoke("Who reports to the CEO?")
```
    Pros: Full control, integrates with existing Neo4j
    Cons: Need to manage Neo4j, manual entity extraction


    OPTION 3: LlamaIndex Knowledge Graph Index
    ─────────────────────────────────────────────────────────────────
```python
    from llama_index.core import KnowledgeGraphIndex

    kg_index = KnowledgeGraphIndex.from_documents(
        documents,
        max_triplets_per_chunk=10,
        include_embeddings=True
    )
    query_engine = kg_index.as_query_engine()
    response = query_engine.query("Who works in Engineering?")
```
    Pros: Easy to use, good LlamaIndex integration
    Cons: Less powerful than full GraphRAG


    OPTION 4: Hybrid - Vector + Graph
    ─────────────────────────────────────────────────────────────────
    Combine traditional RAG with graph traversal:

    1. Vector search to find relevant documents
    2. Extract entities from retrieved docs
    3. Graph traversal for multi-hop reasoning
    4. LLM synthesizes final answer

    Pros: Best of both worlds
    Cons: More complex to implement


    WHEN TO USE GRAPHRAG:
    ─────────────────────────────────────────────────────────────────
    ✅ Documents describe relationships (org charts, research papers)
    ✅ Queries need multi-hop reasoning
    ✅ "Who/what is connected to X?" type questions
    ✅ Need global summarization across documents

    ❌ Simple fact retrieval (use standard RAG)
    ❌ Small document sets (<100 docs)
    ❌ Real-time indexing requirements
    ❌ Cost-sensitive applications (indexing is expensive)
    
### KEY TAKEAWAYS

    1. Traditional RAG fails at multi-hop reasoning
    2. GraphRAG builds knowledge graphs from documents
    3. Entities (nodes) + Relationships (edges) = traversable structure
    4. Local search: traverse graph for specific answers
    5. Global search: use community summaries for themes
    6. Use when: relationships matter, multi-hop queries expected
    7. Microsoft GraphRAG is the go-to production implementation

![alt text](docs/image-49.png)

**ColPali** is *not* "send an image + prompt to a VLM to turn it into text paragraphs for chunking." What you just described is **VLM captioning / multimodal ingestion**, which is a *different* pattern from ColPali.

### 1. What You Described (VLM Captioning / Conversion)

* **Pipeline:** Page image → VLM prompt (*"summarize this table/page into text"*) → chunk text → embed text vectors → store in a standard text vector DB.
* **Weakness:** You still have a lossy text bottleneck—if the captioner paraphrases or drops a cell value, retrieval can never recover it.

### 2. What ColPali Actually Does (No Text Chunks at Index Time)

* **Indexing:** Renders the page as an image and runs a vision-language backbone (originally PaliGemma) to produce **patch-level embeddings** (e.g., ~1,024 vectors per page) directly in embedding space—no OCR, no text chunks, no paragraph rewriting.
* **Retrieval:** Encodes the user's text query into token vectors and scores pages via **late interaction (MaxSim)** against those visual patches.
* **Generation:** Hands the **retrieved page image(s)** directly to a multimodal LLM/VLM to answer, rather than feeding it a re-chunked text transcript.

### 3. Why It Still Feels "VLM-Dependent"

You *do* depend on a VLM at **index time** (to compute the visual patch representations) and usually at **answer time** (to read the returned page image), and in practice teams often combine it with hybrid text search or quantization to keep multi-vector storage manageable. The key distinction is simply **embeddings vs. text synthesis**: ColPali stores vectors of the visual layout, not LLM-generated text chunks.

![alt text](docs/image-50.png)