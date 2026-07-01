# CIA-1 Word2Vec — Full Project Explainer

**Project**: NLP Experiential Learning Assignment — Domain-Specific Word2Vec  
**Domain**: Artificial Intelligence  
**Language**: Python (NumPy only — no ML libraries)

---

## What This Project Actually Does

This project builds a **Word2Vec model from scratch** to learn word embeddings (numerical representations of words) from a corpus of AI-related Wikipedia articles. It then uses those embeddings to find semantically similar words.

The core idea: **words that appear in similar contexts should have similar meanings**. So if "neural" and "deep" frequently appear near the same words, their learned vectors will be close together.

```mermaid
flowchart LR
    A["corpus_fetcher.py<br/>Fetch 35 Wikipedia articles"] --> B["ai_corpus.txt<br/>~152K words raw text"]
    B --> C["build_pipeline.py<br/>Preprocess → Train → Validate"]
    C --> D["report.md<br/>Results & analysis"]
```

The pipeline has **3 files**:

| File | Role | Lines |
|------|------|-------|
| [corpus_fetcher.py](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/corpus_fetcher.py) | Downloads AI articles from Wikipedia | 104 |
| [build_pipeline.py](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py) | Preprocessing + Word2Vec training + report | 405 |
| [report.md](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/report.md) | Auto-generated results document | 212 |

---

## Part 1: Corpus Fetcher — Getting the Data

**File**: [corpus_fetcher.py](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/corpus_fetcher.py)

### 1.1 Defining the Topics

The script starts by defining **35 AI-related Wikipedia article titles** to download:

```python
AI_TOPICS = [
    "Artificial intelligence",
    "Machine learning",
    "Deep learning",
    "Natural language processing",
    "Neural network",
    "Artificial neural network",
    "Computer vision",
    "Reinforcement learning",
    "Large language model",
    # ... 26 more topics covering robotics, data mining,
    #     ethics, transformers, decision trees, etc.
    "Turing test"
]
```

> [!NOTE]
> The choice of topics matters — the resulting word embeddings will only understand relationships between words that appear in this corpus. If you didn't include "Robotics", the model wouldn't learn anything about robot-related words.

### 1.2 Fetching from Wikipedia's API

Each article is fetched using Wikipedia's **Mediawiki REST API**:

```python
def fetch_wikipedia_text(title):
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": True,   # plain text, not HTML
        "titles": title,
        "format": "json"
    }
    headers = {
        "User-Agent": "NLPAcademicStudyBot/1.0 (academic.nlp.project@example.com)"
    }
    response = requests.get(url, params=params, headers=headers, timeout=15)
    data = response.json()
    pages = data.get("query", {}).get("pages", {})
    for page_id, page_data in pages.items():
        if "extract" in page_data:
            return page_data["extract"]
```

**What's happening here:**
- `"explaintext": True` tells Wikipedia to return **plain text** instead of HTML markup
- The `User-Agent` header is required by Wikipedia's API policy — they block requests without it
- The response JSON has a nested structure: `query → pages → {page_id} → extract`, which is the article text
- `timeout=15` prevents the script from hanging if Wikipedia is slow

### 1.3 Cleaning the Text

Raw Wikipedia text contains section headers like `== See also ==` that would pollute the corpus:

```python
def clean_text(text):
    # Remove section headers like == See also == or === History ===
    text = re.sub(r'==+ [^=]+ ==+', '', text)
    # Remove excessive blank lines
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    return '\n'.join(lines)
```

**What's happening here:**
- The regex `==+ [^=]+ ==+` matches any Wikipedia-style heading (e.g., `== History ==`, `=== Subtopic ===`)
- Empty/whitespace-only lines are stripped out
- The result is clean paragraph text

### 1.4 Building the Final Corpus

```python
def build_corpus(output_path):
    all_text = []
    for topic in AI_TOPICS:
        text = fetch_wikipedia_text(topic)
        if text:
            cleaned = clean_text(text)
            all_text.append(cleaned)
    
    full_corpus = "\n\n".join(all_text)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_corpus)
```

All 35 articles are concatenated with double-newlines between them and saved as [ai_corpus.txt](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/ai_corpus.txt) (~1 MB, ~152K words).

---

## Part 2: Text Preprocessing

**File**: [build_pipeline.py](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py) — the [preprocess_text](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py#L178-L199) function.

Raw text is messy. Before training, it must be cleaned into a uniform format.

### 2.1 The Preprocessing Pipeline

```python
def preprocess_text(path):
    with open(path, encoding='utf-8') as f:
        text = f.read()

    raw = nltk.sent_tokenize(text)          # Step 1: Split into sentences

    lem = WordNetLemmatizer()
    sw  = set(stopwords.words('english'))   # "the", "is", "at", "and", etc.

    sentences = []
    for s in raw:
        tokens = re.findall(r'[a-z]+', s.lower())                      # Step 2 & 3
        cleaned = [lem.lemmatize(w) for w in tokens if w not in sw and len(w) > 2]  # Step 4, 5 & 6
        if len(cleaned) >= 3:               # Step 6 continued
            sentences.append(cleaned)

    return sentences
```

Here's what each step does:

| Step | Operation | Example |
|------|-----------|---------|
| 1 | **Sentence tokenization** — NLTK splits text at sentence boundaries | `"AI is great. ML too."` → `["AI is great.", "ML too."]` |
| 2 | **Lowercasing** — `.lower()` | `"Neural Network"` → `"neural network"` |
| 3 | **Word tokenization + punctuation removal** — regex `[a-z]+` keeps only alphabetic words | `"state-of-the-art (SOTA)"` → `["state", "of", "the", "art", "sota"]` |
| 4 | **Stop-word removal** — removes common English words | `["state", "of", "the", "art"]` → `["state", "art"]` |
| 5 | **Lemmatization** — reduces words to base form | `"networks"` → `"network"`, `"running"` → `"running"` (noun form) |
| 6 | **Filtering** — drop words ≤ 2 chars, drop sentences < 3 tokens | Removes `"AI"`, `"ML"`, `"is"` (too short) |

> [!IMPORTANT]
> **Why lemmatize?** Without it, "network", "networks", and "networked" would be 3 separate words. Lemmatization collapses them into one, so the model has more data per word and learns better representations.

> [!WARNING]
> The regex `[a-z]+` drops **all numbers, hyphens, and special characters**. So technical terms like "GPT-4" become just `"gpt"`, and numbers like "2024" disappear entirely. This is a deliberate simplification for this assignment.

---

## Part 3: The Word2Vec Implementation

**File**: [build_pipeline.py](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py) — the [Word2Vec class](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py#L34-L174).

This is the heart of the project — a **complete Word2Vec implementation using only NumPy**.

### 3.1 Core Idea Behind Word2Vec

Word2Vec learns a vector (list of numbers) for each word such that words appearing in similar contexts get similar vectors.

```
"The neural network was trained on data"
"The deep    network was tested  on data"
                ↑
        "neural" and "deep" appear in the same context
        → their vectors should be similar
```

There are two architectures:

```mermaid
flowchart TB
    subgraph CBOW ["CBOW (Continuous Bag of Words)"]
        direction TB
        C1["Context words:<br/>'the', 'neural', 'was', 'trained'"] --> P1["Predict center word:<br/>'network'"]
    end
    subgraph SG ["Skip-gram"]
        direction TB
        C2["Center word:<br/>'network'"] --> P2["Predict context words:<br/>'the', 'neural', 'was', 'trained'"]
    end
```

### 3.2 Initialization

```python
class Word2Vec:
    def __init__(self, architecture='cbow', vector_size=100, window_size=5,
                 learning_rate=0.025, min_count=3, negative_samples=5, subsample_t=1e-4):
        self.architecture = architecture
        self.vector_size = vector_size       # dimensionality of word vectors
        self.window_size = window_size       # how many words left/right to consider
        self.lr0 = learning_rate             # initial learning rate
        self.min_count = min_count           # ignore words appearing fewer than 3 times
        self.negative_samples = negative_samples  # 5 fake pairs per real pair
        self.subsample_t = subsample_t       # threshold for downsampling frequent words

        self.W_in = None    # input  embeddings matrix (vocab_size × vector_size)
        self.W_out = None   # output embeddings matrix (vocab_size × vector_size)
```

**Key parameters explained:**

| Parameter | Value | Why it matters |
|-----------|-------|---------------|
| `vector_size` | 50 or 100 | How many dimensions each word vector has. More = richer, but needs more data |
| `window_size` | 2 or 5 | How far left/right to look for context. 2 = syntactic, 5 = semantic |
| `min_count` | 3 | Words appearing < 3 times are too rare to learn good vectors for |
| `negative_samples` | 5 | For every real word pair, generate 5 fake pairs for contrast |
| `subsample_t` | 10⁻⁴ | Randomly skip very frequent words like "use", "system" so rare words get more attention |

### 3.3 Building the Vocabulary

```python
def build_vocab(self, sentences):
    counts = Counter(w for s in sentences for w in s)
    self.i2w = [w for w, c in counts.most_common() if c >= self.min_count]
    self.w2i = {w: i for i, w in enumerate(self.i2w)}
    self.vocab_size = len(self.i2w)

    # Xavier-style init for input; zero for output
    scale = 0.5 / self.vector_size
    self.W_in  = np.random.uniform(-scale, scale,
                    (self.vocab_size, self.vector_size)).astype(np.float32)
    self.W_out = np.zeros((self.vocab_size, self.vector_size), dtype=np.float32)

    # Unigram noise distribution (freq^0.75)
    freqs = np.array([counts[w] for w in self.i2w], dtype=np.float64)
    pow_freqs = freqs ** 0.75
    pow_freqs /= pow_freqs.sum()
    TABLE_SZ = 500_000
    self.neg_table = np.random.choice(self.vocab_size, size=TABLE_SZ, p=pow_freqs)
```

**What's happening here, step by step:**

1. **Count all words** across all sentences
2. **Filter rare words** — only keep words appearing ≥ 3 times
3. **Create two lookup mappings**: `w2i` (word → index) and `i2w` (index → word)
4. **Initialize two weight matrices**:
   - `W_in` — the **input embeddings** (randomly initialized with small values). This is what becomes the final word vectors.
   - `W_out` — the **output embeddings** (initialized to zeros). Used during training only, discarded after.
5. **Build a negative sampling table** — a pre-computed array of 500K word indices, weighted by `frequency^0.75`. This is a lookup trick from the original Word2Vec paper that makes sampling negative examples very fast.

> [!TIP]
> **Why `freq^0.75`?** Raising to the 0.75 power smooths the distribution. Without it, extremely common words (like "data") would be sampled as negatives way too often, and rare words (like "tamer") almost never. The 0.75 exponent was empirically found by Mikolov et al. to work best.

### 3.4 Subsampling Frequent Words

```python
def _subsample(self, sentences):
    t = self.subsample_t   # 1e-4
    out = []
    for s in sentences:
        kept = []
        for w in s:
            if w not in self.w2i:
                continue
            f = self.word_freqs[self.w2i[w]]
            p_keep = min(1.0, (np.sqrt(f / t) + 1) * (t / f))
            if np.random.random() < p_keep:
                kept.append(self.w2i[w])
        if len(kept) > 1:
            out.append(np.array(kept, dtype=np.int32))
    return out
```

**What's happening here:**

Very frequent words like "used", "system", "data" appear in almost every sentence. They dominate training but carry little unique meaning. Subsampling **randomly drops** frequent words with a probability based on their frequency:

- If a word is very frequent (high `f`), `p_keep` is low → it gets dropped often
- If a word is rare (low `f`), `p_keep` ≈ 1.0 → it's almost always kept

The formula `p_keep = min(1.0, (√(f/t) + 1) × (t/f))` is directly from the [original Word2Vec paper](https://arxiv.org/abs/1301.3781).

### 3.5 The Training Loop (The Core Algorithm)

This is the most important part of the entire project:

```python
def train(self, sentences, epochs=5):
    ns = self.negative_samples  # 5

    for epoch in range(1, epochs + 1):
        indexed = self._subsample(sentences)   # convert words → indices, with subsampling
        np.random.shuffle(indexed)             # shuffle sentence order each epoch
        lr = self.lr0 * max(1e-4, 1.0 - (epoch - 1) / epochs)   # decay learning rate

        for sent in indexed:
            L = len(sent)
            for pos in range(L):
                center = sent[pos]
                lo = max(0, pos - self.window_size)
                hi = min(L, pos + self.window_size + 1)
                ctx = [sent[j] for j in range(lo, hi) if j != pos]
                if not ctx:
                    continue

                # Sample 5 random "negative" words
                neg = self.neg_table[
                    np.random.randint(0, len(self.neg_table), size=ns)
                ]
```

**What's happening here:**

For every word position in every sentence:
1. Pick the **center word** at that position
2. Find all **context words** within the window (e.g., 2 words left and 2 words right)
3. Sample **5 negative (random) words** from the pre-built noise table

Then the actual weight updates depend on the architecture:

#### CBOW Training

```python
if self.architecture == 'cbow':
    # h = average of all context word vectors
    h = self.W_in[ctx].mean(axis=0)              # (dim,)
    
    # targets = [center_word, neg1, neg2, neg3, neg4, neg5]
    # labels  = [1,           0,    0,    0,    0,    0   ]
    o = self.W_out[targets]                       # (6, dim)
    z = o @ h                                     # (6,) — dot products
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -8, 8)))  # sigmoid
    err = sig - labels                            # error signal
    
    # Update output weights
    grad_h = err @ o                              # gradient for h
    self.W_out[targets] -= lr * np.outer(err, h)
    
    # Update input weights (context words)
    self.W_in[ctx] -= lr * (grad_h / len(ctx))
```

**CBOW logic in plain English:**
1. Average the input vectors of all context words → this is the "prediction" (`h`)
2. Compute dot product of `h` with the output vectors of (a) the real center word and (b) 5 random negative words
3. Apply sigmoid: if dot product is high → sigmoid ≈ 1 → model thinks these are related
4. The error is `sigmoid - label`: for the real word (label=1), we want sigmoid close to 1; for negatives (label=0), we want sigmoid close to 0
5. Update weights to **reduce the error** using gradient descent

#### Skip-gram Training

```python
else:  # skipgram
    h = self.W_in[center]                         # (dim,)
    for c in ctx:
        tgt = np.concatenate(([c], neg))          # [context_word, 5 negatives]
        lab = np.zeros(1 + ns, dtype=np.float32)
        lab[0] = 1.0                              # only the context word is "real"
        
        o = self.W_out[tgt]
        z = o @ h
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -8, 8)))
        err = sig - lab
        
        grad_h = err @ o
        self.W_out[tgt] -= lr * np.outer(err, h)
        self.W_in[center] -= lr * grad_h
```

**Skip-gram logic in plain English:**
1. Take the center word's input vector
2. For **each** context word individually:
   - Try to distinguish the real context word from 5 random negatives
   - Update the center word's vector and the context/negative output vectors

> [!IMPORTANT]
> **Key difference**: CBOW predicts **one** center word from **all** context words (faster, fewer updates). Skip-gram predicts **each** context word separately from the center word (more updates, better for rare words).

### 3.6 Learning Rate Decay

```python
lr = self.lr0 * max(1e-4, 1.0 - (epoch - 1) / epochs)
```

The learning rate starts at `0.025` and linearly decreases each epoch:

| Epoch | Learning Rate |
|-------|--------------|
| 1 | 0.025 |
| 2 | 0.020 |
| 3 | 0.015 |
| 4 | 0.010 |
| 5 | 0.005 |

This is standard practice — large steps early for fast learning, small steps later for fine-tuning.

### 3.7 Finding Similar Words

After training, the `W_in` matrix contains the learned word vectors. To find similar words:

```python
def most_similar(self, word, topn=5):
    v = self.W_in[self.w2i[word]]              # get the query word's vector
    nv = np.linalg.norm(v)                     # its magnitude (length)
    
    norms = np.linalg.norm(self.W_in, axis=1)  # magnitudes of ALL word vectors
    norms[norms == 0] = 1.0                    # avoid division by zero
    
    sims = (self.W_in @ v) / (norms * nv)      # cosine similarity with every word
    top = np.argsort(sims)[::-1]               # sort descending
    
    out = []
    for i in top:
        if self.i2w[i] != word:                # skip the word itself
            out.append((self.i2w[i], float(sims[i])))
        if len(out) == topn:
            break
    return out
```

**Cosine similarity** measures the angle between two vectors:
- `1.0` = identical direction (perfectly similar)
- `0.0` = perpendicular (unrelated)
- `-1.0` = opposite direction (opposite meaning)

The formula: `cos(A, B) = (A · B) / (|A| × |B|)`

This computes the cosine similarity of the query word against **every other word** in the vocabulary, then returns the top 5.

---

## Part 4: The Main Pipeline

**File**: [build_pipeline.py](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py) — the [main](file:///e:/Ora/BKs/NLP/CIA-1-word2vec/build_pipeline.py#L341-L404) function.

### 4.1 Orchestration

```python
def main():
    corpus_path = "ai_corpus.txt"
    sentences = preprocess_text(corpus_path)

    # Limit corpus for fast training
    MAX_SENTENCES = 1500
    if len(sentences) > MAX_SENTENCES:
        sentences = sentences[:MAX_SENTENCES]

    validation_words = [
        'intelligence', 'learning', 'network', 'data', 'algorithm',
        'model', 'computer', 'system', 'language', 'training'
    ]

    configs = [
        {"name": "Model 1", "architecture": "cbow",    "window_size": 2, "vector_size": 50},
        {"name": "Model 2", "architecture": "cbow",    "window_size": 5, "vector_size": 100},
        {"name": "Model 3", "architecture": "skipgram", "window_size": 2, "vector_size": 50},
        {"name": "Model 4", "architecture": "skipgram", "window_size": 5, "vector_size": 100},
    ]
```

**What's happening here:**
1. Cap at 1500 sentences to keep training time reasonable (~2-5 minutes instead of 20+)
2. Define **10 domain-specific test words** to validate the models
3. Define **4 model configurations** that vary across 3 axes:
   - Architecture: CBOW vs Skip-gram
   - Window size: 2 (narrow) vs 5 (wide)
   - Vector dimensions: 50 (compact) vs 100 (rich)

### 4.2 Training All Models

```python
    models = {}
    for cfg in configs:
        m = Word2Vec(
            architecture=cfg["architecture"],
            vector_size=cfg["vector_size"],
            window_size=cfg["window_size"],
        )
        m.build_vocab(sentences)
        m.train(sentences, epochs=3)
        models[cfg["name"]] = m
```

Each model is trained independently on the **same preprocessed data**, but with different hyperparameters — this lets you compare how each setting affects the quality of learned embeddings.

### 4.3 Validation

```python
    results = {}
    for word in validation_words:
        results[word] = {}
        for mname, model in models.items():
            sims = model.most_similar(word, topn=5)
            results[word][mname] = sims
```

For each of the 10 test words, query all 4 models for the top-5 most similar words. This produces the comparison tables in the report.

---

## Part 5: The Results — What the Models Learned

### Example: "intelligence"

| Rank | Model 1 (CBOW, W=2, D=50) | Model 4 (Skip-gram, W=5, D=100) |
|:----:|:---|:---|
| 1 | `worker` (0.438) | `neural` (0.969) |
| 2 | `measured` (0.426) | `meaning` (0.965) |
| 3 | `changing` (0.398) | `algorithm` (0.964) |
| 4 | `hinton` (0.393) | `learning` (0.963) |
| 5 | `pension` (0.389) | `data` (0.963) |

**Model 1** (CBOW, small window, low dimensions) returns essentially **random noise** — "pension" and "worker" have nothing to do with "intelligence" in the AI domain.

**Model 4** (Skip-gram, large window, high dimensions) nails it — "neural", "algorithm", "learning", and "data" are all core AI concepts closely related to "intelligence".

### Why Model 4 Wins

| Factor | Effect |
|--------|--------|
| **Skip-gram** | Makes separate predictions for each context word → more gradient updates → better learning, especially for rare words |
| **Window = 5** | Sees broader context → captures thematic/semantic relationships, not just adjacent word pairs |
| **Dim = 100** | More dimensions → can encode finer distinctions between word meanings |

> [!CAUTION]
> The similarity scores for Model 4 are suspiciously high (0.95+). This is a known artifact of training on a small corpus with high dimensions — the vectors tend to cluster together. With a larger corpus (millions of words), the scores would be more spread out and discriminative.

---

## How to Run It

### Prerequisites

```
Python 3.8+
numpy
nltk
requests
```

### Step-by-Step

```bash
# 1. Install dependencies
pip install numpy nltk requests

# 2. Navigate to the project
cd e:\Ora\BKs\NLP\CIA-1-word2vec

# 3. (Optional) Re-fetch the corpus — only if ai_corpus.txt is missing
python corpus_fetcher.py

# 4. Run the full pipeline
python build_pipeline.py
```

**Expected output** (takes ~2-5 minutes):

```
Setting up NLTK resources...
Preprocessing corpus …
  Raw sentences: 7049
  Preprocessed sentences: 1500
  Preprocessed words:     20489

============================================================
  Model 1: CBOW  window=2  dim=50
============================================================
  Vocabulary: 1423 words
  Training CBOW  dim=50  win=2  epochs=3
    Epoch 1/3  lr=0.025000  updates=14231  time=3.2s
    Epoch 2/3  lr=0.016667  updates=14198  time=6.5s
    Epoch 3/3  lr=0.008333  updates=14205  time=9.8s

... (repeats for Models 2, 3, 4) ...

============================================================
  SIMILARITY RESULTS
============================================================

-- INTELLIGENCE --
  Model 1: neural(0.438), ...
  ...

report.md generated successfully!
All done!
```

The script outputs:
1. **Console**: training progress + similarity results
2. **report.md**: a formatted markdown report with all comparison tables

---

## Key Concepts Summary

| Concept | One-line explanation |
|---------|---------------------|
| **Word2Vec** | Learns numerical vectors for words based on their context |
| **CBOW** | Predicts center word from surrounding context (fast, good for common words) |
| **Skip-gram** | Predicts surrounding context from center word (slower, better for rare words) |
| **Negative Sampling** | Instead of updating all vocab weights, only update a few random "negative" words |
| **Subsampling** | Randomly skip very frequent words to give rare words more training signal |
| **Cosine Similarity** | Measures angle between two vectors: 1 = identical, 0 = unrelated |
| **Window Size** | How many words left/right to consider as context. Larger = more semantic |
| **Vector Dimensions** | Length of word vectors. More dimensions = richer but needs more data |
| **Learning Rate Decay** | Start with big steps, gradually shrink to fine-tune |
| **Lemmatization** | Collapse word forms to base form ("networks" → "network") |
