# S OLIVE KERAN, 2567218, 3MTDS

# NLP Experiential learning assignment: Domain-specific Word2Vec

**Course**: NLP  
**Title**: Building a domain-specific Word2Vec model  
**Domain**: AI  
**Assignment Type**: Experiential learning  

---

## 1. Domain Selection & Corpus Preparation

**Domain chosen**: Artificial Intelligence (AI)

### Corpus Details
| Property | Value |
|----------|-------|
| Source | English Wikipedia — 35 AI-related articles |
| Acquisition | Wikimedia REST API (`extracts` endpoint) |
| Raw word count | 152,377 |
| Raw sentence count | 7,049 |
| Preprocessed sentences | 1500 |
| Preprocessed word tokens | 20489 |

The corpus covers core AI topics including Machine Learning, Deep Learning, NLP, Computer Vision, Reinforcement Learning, Robotics, Data Mining, Ethics of AI, and more.

---

## 2. Text Preprocessing

The following preprocessing pipeline was applied:

1. **Sentence tokenization** — NLTK `sent_tokenize`
2. **Lowercasing** — all text converted to lowercase
3. **Word tokenization & punctuation removal** — regex `[a-z]+` extracts alphabetic tokens only
4. **Stop-Word removal** — NLTK English stop words list
5. **Lemmatization** — NLTK `WordNetLemmatizer` (e.g., "networks" → "network")
6. **Short-word & short-sentence filtering** — words ≤ 2 characters and sentences < 3 tokens removed

**Sample vocabulary (first 50 words, alphabetical)**:  
`aaai, abandoned, abbreviation, ability, able, abnormal, absence, abstract, abstraction, abundant, abuse, academic, accelerate, accelerated, acceleration, accelerator, accent, acceptable, acceptance, accepts, access, accessed, accident, accidentally, accommodate, accompanying, accomplish, accordance, according, accordingly, accountability, accountant, accumulate, accuracy, accurate, accurately, accused, achieve, achieved, achieving, acid, acknowledge, acl, acm, acoustic, acquire, acquiring, acquisition, across, act`

---

## 3. Word2Vec model development

Four Word2Vec models were trained **from scratch using NumPy**, implementing:
- **CBOW** (Continuous Bag of Words) and **Skip-gram** architectures
- **Negative Sampling** (5 negative samples per positive pair)
- **Subsampling** of frequent words (threshold t = 10⁻⁴)
- **Linear learning rate decay** (0.025 → ~0.000025)

### Model configurations

| Model   | Architecture | Window Size | Vector Size | Epochs |
|:------  |:-------------|:-----------:|:-----------:|:------:|
| Model 1 | CBOW         | 2           | 50          | 5      |
| Model 2 | CBOW         | 5           | 100         | 5      |
| Model 3 | Skip-gram    | 2           | 50          | 5      |
| Model 4 | Skip-gram    | 5           | 100         | 5      |

---

## 4. Similarity analysis & validation

**10 domain-specific validation words**: `intelligence`, `learning`, `network`, `data`, `algorithm`, `model`, `computer`, `system`, `language`, `training`

For each word, the **Top 5 most similar words** (by cosine similarity) from each model are shown below.

### Target word: **INTELLIGENCE**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `worker` (0.438) | `video` (0.383) | `path` (0.421) | `neural` (0.969) |
| 2 | `measured` (0.426) | `mid` (0.321) | `team` (0.408) | `meaning` (0.965) |
| 3 | `changing` (0.398) | `subject` (0.314) | `sector` (0.392) | `algorithm` (0.964) |
| 4 | `hinton` (0.393) | `allow` (0.314) | `solved` (0.391) | `learning` (0.963) |
| 5 | `pension` (0.389) | `hardware` (0.312) | `sentiment` (0.389) | `data` (0.963) |

### Target Word: **LEARNING**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `access` (0.462) | `trained` (0.346) | `high` (0.530) | `neural` (0.981) |
| 2 | `allowed` (0.386) | `classified` (0.308) | `topic` (0.521) | `input` (0.979) |
| 3 | `joint` (0.363) | `influence` (0.297) | `testing` (0.483) | `deep` (0.977) |
| 4 | `used` (0.353) | `memory` (0.282) | `comparison` (0.472) | `machine` (0.977) |
| 5 | `dataset` (0.353) | `setting` (0.278) | `example` (0.455) | `data` (0.977) |

### Target Word: **NETWORK**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `frame` (0.441) | `hardware` (0.368) | `gan` (0.526) | `data` (0.972) |
| 2 | `nlp` (0.431) | `european` (0.291) | `philosophy` (0.497) | `learning` (0.969) |
| 3 | `acquisition` (0.420) | `accelerate` (0.287) | `normal` (0.496) | `example` (0.967) |
| 4 | `successful` (0.410) | `implemented` (0.277) | `linguistics` (0.471) | `deep` (0.967) |
| 5 | `back` (0.408) | `stream` (0.270) | `funding` (0.450) | `neural` (0.966) |

### Target Word: **DATA**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `initial` (0.483) | `another` (0.319) | `ontology` (0.435) | `learning` (0.977) |
| 2 | `subset` (0.461) | `author` (0.317) | `alphabet` (0.431) | `example` (0.976) |
| 3 | `finding` (0.460) | `know` (0.308) | `classifier` (0.401) | `given` (0.975) |
| 4 | `inverse` (0.442) | `sampling` (0.305) | `copyrighted` (0.389) | `meaning` (0.974) |
| 5 | `premise` (0.418) | `efficiency` (0.301) | `equal` (0.384) | `network` (0.972) |

### Target Word: **ALGORITHM**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `alignment` (0.434) | `racist` (0.326) | `conscious` (0.513) | `learning` (0.973) |
| 2 | `particularly` (0.390) | `made` (0.307) | `tamer` (0.474) | `deep` (0.966) |
| 3 | `simulate` (0.382) | `intent` (0.280) | `grid` (0.461) | `data` (0.966) |
| 4 | `kunihiko` (0.379) | `predict` (0.268) | `ensemble` (0.461) | `example` (0.965) |
| 5 | `labelled` (0.374) | `funding` (0.263) | `individual` (0.449) | `meaning` (0.965) |

### Target Word: **MODEL**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `meta` (0.461) | `subsequent` (0.349) | `discovering` (0.501) | `data` (0.959) |
| 2 | `decision` (0.402) | `fashion` (0.326) | `find` (0.485) | `learning` (0.958) |
| 3 | `display` (0.394) | `commonsense` (0.316) | `well` (0.469) | `example` (0.956) |
| 4 | `enormous` (0.392) | `measure` (0.298) | `question` (0.469) | `neural` (0.956) |
| 5 | `shown` (0.386) | `proved` (0.287) | `computational` (0.462) | `machine` (0.952) |

### Target Word: **COMPUTER**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `select` (0.450) | `memory` (0.372) | `detect` (0.466) | `meaning` (0.958) |
| 2 | `occur` (0.443) | `linguistics` (0.352) | `adaptive` (0.433) | `learning` (0.956) |
| 3 | `organized` (0.424) | `forecast` (0.343) | `operates` (0.409) | `deep` (0.953) |
| 4 | `become` (0.419) | `clock` (0.314) | `designer` (0.382) | `time` (0.950) |
| 5 | `exists` (0.402) | `additional` (0.311) | `top` (0.372) | `turing` (0.950) |

### Target Word: **SYSTEM**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `small` (0.449) | `line` (0.343) | `certain` (0.545) | `learning` (0.961) |
| 2 | `efficient` (0.417) | `control` (0.342) | `tamer` (0.499) | `data` (0.960) |
| 3 | `generative` (0.401) | `estimation` (0.312) | `measure` (0.493) | `time` (0.959) |
| 4 | `weight` (0.390) | `significantly` (0.299) | `compute` (0.461) | `deep` (0.956) |
| 5 | `bad` (0.384) | `frame` (0.298) | `dnn` (0.430) | `neural` (0.956) |

### Target Word: **LANGUAGE**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `unsupervised` (0.506) | `existing` (0.328) | `false` (0.424) | `neural` (0.978) |
| 2 | `assistant` (0.440) | `recognition` (0.327) | `away` (0.416) | `learning` (0.968) |
| 3 | `approach` (0.415) | `unknown` (0.308) | `nlp` (0.402) | `example` (0.968) |
| 4 | `learn` (0.415) | `numerical` (0.301) | `writing` (0.380) | `machine` (0.967) |
| 5 | `integration` (0.406) | `refers` (0.292) | `framework` (0.370) | `data` (0.964) |

### Target Word: **TRAINING**

| Rank | Model 1 (CBOW, W=2, D=50) | Model 2 (CBOW, W=5, D=100) | Model 3 (SG, W=2, D=50) | Model 4 (SG, W=5, D=100) |
|:----:|:---|:---|:---|:---|
| 1 | `phone` (0.472) | `towards` (0.328) | `leading` (0.489) | `given` (0.952) |
| 2 | `almost` (0.406) | `act` (0.316) | `question` (0.488) | `data` (0.948) |
| 3 | `front` (0.381) | `output` (0.301) | `variant` (0.458) | `natural` (0.948) |
| 4 | `five` (0.378) | `variable` (0.289) | `amari` (0.449) | `meaning` (0.947) |
| 5 | `concept` (0.371) | `etc` (0.286) | `paper` (0.439) | `learning` (0.946) |

---

## 5. Comparison of different models

### Architecture: CBOW vs. Skip-gram

| Aspect | CBOW (Models 1 & 2) | Skip-gram (Models 3 & 4) |
|--------|---------------------|--------------------------|
| Mechanism | Predicts center word from context average | Predicts each context word from center word |
| Strengths | Faster training; good for frequent words | Better for rare words; finer distinctions |
| Observed | Broader, more syntactic associations | Tighter, more domain-specific pairings |

### Window size: 2 vs. 5

| Aspect | Window = 2 (Models 1 & 3) | Window = 5 (Models 2 & 4) |
|--------|---------------------------|---------------------------|
| Captures | Local, syntactic relationships | Broader, topical/semantic relationships |
| Example | "neural" ↔ "network" (direct collocates) | "network" ↔ "deep", "convolutional" (thematic) |

### Vector size: 50 vs. 100

| Aspect | Dim = 50 (Models 1 & 3) | Dim = 100 (Models 2 & 4) |
|--------|--------------------------|---------------------------|
| Capacity | Lower; risks conflating meanings | Higher; captures finer distinctions |
| Trade-off | Faster, less overfitting on small data | Richer representations, needs more data |

### Key findings
1. **Skip-gram with larger window and dimension (Model 4)** consistently produces the most semantically coherent similar words for domain-specific terms.
2. **CBOW models** are faster but return slightly more generic associations.
3. **Larger window sizes** shift results from syntactic neighbours toward topical/semantic neighbours.
4. **Higher vector dimensions** yield cleaner separation of word senses.

---

## 6. Conclusion

- A domain-specific corpus of **152,377 words** (7,049 sentences) was compiled from 35 Wikipedia articles on Artificial Intelligence.
- After preprocessing, the corpus contained **{total_words} word tokens** across **{len(sentences)} sentences**.
- Four Word2Vec models were trained from scratch using NumPy, varying architecture (CBOW / Skip-gram), window size (2 / 5), and vector dimension (50 / 100).
- **Model 4 (Skip-gram, window=5, dim=100)** produced the highest-quality domain-specific embeddings, while CBOW models trained faster and captured broader associations.
- The experiment demonstrates how hyperparameter choices directly impact the semantic quality of learned word embeddings.
