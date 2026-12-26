# Consistency.AI — Doubt Router (Assignment A4)

An AI/ML classifier that reads a student's question and routes it to one of three course topics:
**`Python basics`**, **`DSA`**, or **`Aptitude`**.

## Deliverables Included

| Deliverable | File |
| --- | --- |
| Labelled dataset (120 questions, 40/topic) | [`data/student_doubts.csv`](data/student_doubts.csv) |
| Jupyter / Google Colab notebook (with outputs & plot) | [`doubt_router.ipynb`](doubt_router.ipynb) |
| Training & evaluation script | [`train.py`](train.py) |
| Reusable `route(question) -> topic` module | [`router.py`](router.py) |
| Confusion matrix & saved metrics | [`artifacts/confusion_matrix.png`](artifacts/confusion_matrix.png), [`artifacts/metrics.json`](artifacts/metrics.json) |
| Saved scikit-learn pipeline | [`artifacts/doubt_router_model.joblib`](artifacts/doubt_router_model.joblib) |
| Optional one-page Streamlit demo | [`app.py`](app.py) |

## Dataset Design

`data/student_doubts.csv` contains **120 original student doubts** (`40` per topic) phrased the way college students actually ask them:
- **Python basics:** syntax errors, mutability, scoping, comprehensions, OOP, exceptions, file I/O, virtual environments, string/list methods.
- **DSA:** linked lists, trees, graphs, sorting, hashing, two pointers, sliding window, DP, greedy, Big-O complexity.
- **Aptitude:** speed/distance/time, percentages, profit/loss, probability, permutations, averages, mixtures, clocks, syllogisms, coding-decoding, geometry.

Cross-topic phrasings (e.g., recursion in Python vs DSA, palindromes via slicing vs two pointers, word problems with numbers) were included intentionally so evaluation measures real ambiguity instead of trivial keyword matching.

## Evaluation Results

Using a leak-free scikit-learn `Pipeline` (`TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english')` → `LogisticRegression(C=2.0, max_iter=1000)`):

- **Train / Test Split:** 90 train / 30 held-out test (25% stratified)
- **Held-out Test Accuracy:** **83.33% (25/30)**
- **5-Fold Stratified CV (LogReg):** **87.50% ± 7.91%**
- **5-Fold Stratified CV (MultinomialNB baseline):** **86.67% ± 10.00%**

### Confusion Matrix (Held-Out Test Split)

![Confusion matrix](artifacts/confusion_matrix.png)

Rows = Actual topic, Columns = Predicted topic (`['Python basics', 'DSA', 'Aptitude']`):

```text
[[ 8  2  0]   # Python basics
 [ 0 10  0]   # DSA
 [ 3  0  7]]  # Aptitude
```

## Honest Error Analysis (Held-Out Test Set)

1. **Out-of-vocabulary zero-vector fallback (2 errors — both Aptitude → Python basics):**
   - *"Statements: All pens are books. Some books are bags. Does it follow that some pens are bags?"*
   - *"How many diagonals does a regular octagon have?"*
   - **Why:** Neither question shares any non-stopword tokens with the 90-question training set. When TF-IDF returns an all-zero vector, `LogisticRegression` falls back to its **exact intercept bias** (`Aptitude: 0.144`, `DSA: 0.226`, `Python basics: 0.630`). That explains why both unrelated questions got identical probability scores.
2. **Polysemous word `"code"` (Aptitude → Python basics, `0.389` vs `0.319`):**
   - *"In a certain code, CAT is written as DBU. How is DOG written in that code?"*
   - **Why:** In our small corpus, `"code"` appears in Python contexts (`minimal code`), confusing a coding-decoding reasoning puzzle with Python syntax.
3. **Shared Python/DSA nouns (Python basics → DSA, `0.416` vs `0.393`):**
   - *"How do I join a list of words into one string separated by commas?"*
   - **Why:** `"list"` and `"string"` occur frequently in DSA problems (`linked list`, `permutations of a string`), tipping a very close prediction toward DSA.
4. **Unseen Python terminology (Python basics → DSA, `0.409` vs `0.270`):**
   - *"How do I format floating point numbers to two decimal places using an f-string?"*
   - **Why:** Tokens like `"floating"`, `"decimal"`, and `"f-string"` were unseen during training, leaving `"string"` and `"using"` to steer the prediction toward DSA.

## How to Run

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Train & evaluate

```bash
python train.py
```

This regenerates `artifacts/doubt_router_model.joblib`, `artifacts/metrics.json`, and `artifacts/confusion_matrix.png`.

### 3. Call `route(question)` in Python

```python
from router import route, route_with_confidence

topic = route("How do I reverse a linked list iteratively?")
print(topic)  # -> DSA

topic, scores = route_with_confidence("Why does list.append() return None?")
print(topic, scores)
```

### 4. Open in Jupyter or Google Colab

- **Local Jupyter:** `jupyter notebook doubt_router.ipynb`
- **Google Colab:** Upload `doubt_router.ipynb` and `data/student_doubts.csv` (the notebook automatically checks both `data/student_doubts.csv` and `/content/student_doubts.csv`).

### 5. Run the Streamlit demo (optional)

```bash
streamlit run app.py
```

To deploy live for free, push this repository to GitHub and connect it on [Streamlit Community Cloud](https://share.streamlit.io/) with main file path `app.py`.

## What I Would Improve Next

1. **Detect OOV / low-confidence inputs explicitly:** If the TF-IDF vector norm is `0` or top probability `< 0.55`, route the question to `"Needs TA review"` instead of letting the classifier intercept guess blindly.
2. **Dense semantic embeddings:** Replace or blend TF-IDF with sentence embeddings (e.g., `all-MiniLM-L6-v2` + logistic regression) so unseen phrasing like *syllogisms*, *octagons*, and *f-strings* generalize from meaning rather than exact word overlap.
3. **Larger real-world dataset:** Collect 500–2,000 anonymized student doubts including code snippets, typos, short fragments, and Hinglish phrasing, then add a **multi-label** option for genuine bridge questions (e.g., *"Implementing BFS using a Python deque"*).
4. **Hard-negative evaluation set:** Keep a separate regression test suite of tricky cross-topic questions (`code`, `list`, `string`, `probability`, `recursion`) and re-check it on every model update.

## AI Disclosure

Built with assistance from Antigravity (AI coding assistant) for code scaffolding, notebook generation, and Streamlit UI styling; dataset curation, evaluation interpretation, and final review completed by Mohammad Abrar Ansar.
