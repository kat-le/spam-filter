import nltk
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    try:
        if pkg == "stopwords":
            nltk.data.find("corpora/stopwords")
        elif pkg == "punkt_tab":
            nltk.data.find("tokenizers/punkt_tab/english")
        else:  
            nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from PyPDF2 import PdfReader
import os, glob, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import OneClassSVM


TRAIN_DIR = "data/train"                
VOCAB_PDF = "Spam Dictionary.pdf"        
USE_DICT_VOCAB = os.path.exists(VOCAB_PDF)

# =========================
# Helpers
# =========================

def token_ok(tok: str) -> bool:
    if len(tok) > 40:          
        return False
    if tok.count("_") > 3:     
        return False
    return True

def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)

_stop_words = set(stopwords.words('english'))
_porter = PorterStemmer()

def preprocess(text: str):
    _ = sent_tokenize(text)  
    tokens = word_tokenize(text)                         # tokenization
    words  = [w.lower() for w in tokens if w.isalpha()]  # keep alpha, lowercase
    words  = [w for w in words if w not in _stop_words]  # remove stopwords
    stemmed = [_porter.stem(w) for w in words]           # Porter stemming
    return stemmed

def extract_vocab_from_pdf(pdf_path: str):
    raw = extract_text_from_pdf(pdf_path)
    cleaned = re.sub(r"[^A-Za-z\s]", " ", raw)
    phrases = re.findall(r"[A-Za-z]+(?:\s+[A-Za-z]+)*", cleaned)

    seen = {}
    for ph in phrases:
        ph = re.sub(r"\s+", " ", ph.strip()).lower()
        if not ph:
            continue
        seen.setdefault(ph, None)
        for w in ph.split():
            seen.setdefault(w, None)
    return list(seen.keys())

def build_stemmed_dict_vocab(vocab_terms):
    out = set()
    for term in vocab_terms:
        parts = term.split()
        stemmed_parts = [_porter.stem(p) for p in parts]
        out.add("_".join(stemmed_parts))     
        for sp in stemmed_parts:
            out.add(sp)                     
    return sorted(out)

# =========================
# 1) Load ALL PDFs in "train" directory
# =========================
pdf_paths = sorted(glob.glob(os.path.join(TRAIN_DIR, "*.pdf")))
if not pdf_paths:
    raise FileNotFoundError(f"No .pdf files found in {TRAIN_DIR}")

docs, doc_names = [], []
for p in pdf_paths:
    text = extract_text_from_pdf(p)
    if not text.strip():
        print(f"[WARN] {os.path.basename(p)} appears to contain no extractable text (maybe scanned?).")
    docs.append(text)
    doc_names.append(os.path.basename(p))

print(f"[INFO] Loaded {len(docs)} PDF(s): {', '.join(doc_names)}")

# =========================
# 2) Use dictionary vocabulary
# =========================
vocabulary = None
if USE_DICT_VOCAB:
    print(f"[INFO] Using dictionary vocabulary from: {VOCAB_PDF}")
    vocab_terms = extract_vocab_from_pdf(VOCAB_PDF)
    dict_vocab = build_stemmed_dict_vocab(vocab_terms)
    dict_vocab = [t for t in dict_vocab if token_ok(t)]
    print(f"[INFO] Dictionary terms after stemming: {len(dict_vocab)}")
    vocabulary = dict_vocab  
else:
    print("[INFO] No dictionary PDF found; using full vocabulary from the documents.")

# =========================
# 3) Build TF-IDF 
# =========================
vectorizer = TfidfVectorizer(
    tokenizer=preprocess,  
    preprocessor=None,
    token_pattern=None,               
    vocabulary=vocabulary,             
    ngram_range=(1, 1),
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=True,
)

X = vectorizer.fit_transform(docs) 
terms = vectorizer.get_feature_names_out()
print(f"[INFO] TF-IDF shape: {X.shape}")

# =========================
# 4) Save outputs 
# =========================
tfidf_df = pd.DataFrame(X.toarray(), index=doc_names, columns=terms)
tfidf_df.to_csv("tfidf_matrix.csv")
print("[SAVE] tfidf_matrix.csv")

# =========================
# One-Class Spam Detector 
# =========================
# Train: learn the "spam profile" from ALL training PDFs
oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.15)
oc.fit(X)

# Scores for training PDFs: decision_function > 0 => "inlier" (spam-like)
train_scores = oc.decision_function(X).ravel()
THRESH = np.quantile(train_scores, 0.10) 
train_preds = (train_scores >= THRESH).astype(int)

print("\n=== Training documents ===")
for name, pred, sc in zip(doc_names, train_preds, train_scores):
    print(f"{name:30s} -> {'spam' if pred==1 else 'ham ':3s}  (score={sc:.6f})")

# =========================
# Predict on PDFs in data/test/
# =========================
TEST_DIR = "data/test"
if os.path.isdir(TEST_DIR):
    test_paths = sorted(glob.glob(os.path.join(TEST_DIR, "*.pdf")))
    if test_paths:
        print(f"\n[INFO] Predicting on {len(test_paths)} PDF(s) in {TEST_DIR}")
        test_texts, test_names = [], []
        for p in test_paths:
            txt = extract_text_from_pdf(p)
            test_texts.append(txt)
            test_names.append(os.path.basename(p))

        X_test = vectorizer.transform(test_texts)
        test_scores = oc.decision_function(X_test).ravel()
        test_preds  = (test_scores >= THRESH).astype(int)

        print("\n=== test predictions ===")
        for nm, lab, sc in zip(test_names, test_preds, test_scores):
            print(f"{nm:30s} -> {'spam' if lab==1 else 'ham ':6s}  (score={sc:.6f})")

