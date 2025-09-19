# spam-filter

Setup
1) Create & activate a virtual environment

macOS / Linux

```
python -m venv .venv
source .venv/bin/activate

```
Windows (PowerShell)

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies

```
pip install -r requirements.txt

```

3) One-time NLTK downloads (do this if it is your first time running this script)

```
python -c "import nltk; [nltk.download(x) for x in ['punkt','punkt_tab','stopwords']]"

```

Run

From the project root (with the venv active):

```
python tfidf.py

```

What it does:

- Loads PDFs from data/train/

- NLP preprocessing with NLTK: sentence detection → word_tokenize → keep alphabetic → lowercase → remove stopwords → Porter stem

- Builds TF-IDF features (dictionary-constrained for Spam Dictionary.pdf)

- Trains a OneClassSVM to learn a “spam profile”

- Prints training scores and (if data/test/ has PDFs) prints predictions for test files

Outputs

- tfidf_matrix.csv — TF-IDF matrix (rows=docs, cols=terms, values=weights)

- Console printout:

=== Training documents === → model’s score per training PDF

- Positive ≈ spam-like (inlier), negative ≈ not-spam-like (outlier)

=== test predictions === → label + score for each PDF in data/test/ (if present)
