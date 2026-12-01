"""AI semantic matching for HireSense.

Compares the MEANING of each resume with the job description.

Method 1 (preferred): Sentence-BERT embeddings (a transformer model).
    pip install sentence-transformers
    The model "all-MiniLM-L6-v2" is downloaded on first use (needs internet).

Method 2 (automatic fallback): TF-IDF vectors + cosine similarity, written
in plain Python, so the app still runs when Sentence-BERT is not installed
or is blocked by the computer.

semantic_scores() returns (scores, method_name). Scores are 0-100.
"""

import math
import re
from collections import Counter

MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 100        # the model reads short text, so resumes are cut in chunks
TOP_CHUNKS = 3           # resume score = average of its 3 best matching chunks

_model = None
_model_failed = False


def _load_model():
    global _model, _model_failed

    if _model is not None:
        return _model

    if _model_failed:
        return None

    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    except Exception:       # not installed, blocked DLL, no internet, ...
        _model_failed = True
        return None

    return _model


def _chunks(text):
    words = text.split()
    return [
        " ".join(words[i:i + CHUNK_WORDS])
        for i in range(0, len(words), CHUNK_WORDS)
    ]


def _sbert_scores(model, job_description, texts):
    job_vec = model.encode(
        [job_description], normalize_embeddings=True, show_progress_bar=False
    )[0]
    scores = []

    for text in texts:
        parts = _chunks(text)

        if not parts:
            scores.append(0.0)
            continue

        vectors = model.encode(
            parts, normalize_embeddings=True, show_progress_bar=False
        )
        sims = sorted((float(v @ job_vec) for v in vectors), reverse=True)
        best = sims[:TOP_CHUNKS]
        scores.append(round(max(0.0, sum(best) / len(best)) * 100, 1))

    return scores


# ---------- fallback: TF-IDF + cosine similarity (no libraries needed) ----------

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "we", "our", "you", "your", "should", "can",
    "who", "this", "their", "his", "her", "i", "my", "me", "also", "using",
    "used", "use"
}

TOKEN_RE = re.compile(r"[a-z][a-z0-9+#.]*")


def _tokens(text):
    out = []

    for tok in TOKEN_RE.findall(text.lower()):
        tok = tok.rstrip(".")

        if len(tok) >= 2 and tok not in STOP_WORDS:
            out.append(tok)

    return out


def _tfidf_scores(job_description, texts):
    docs = [_tokens(job_description)] + [_tokens(t) for t in texts]
    n = len(docs)

    df = Counter()
    for doc in docs:
        df.update(set(doc))

    # smoothed inverse document frequency
    idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}

    def vector(doc):
        counts = Counter(doc)
        total = len(doc) or 1
        return {w: (c / total) * idf[w] for w, c in counts.items()}

    def cosine(a, b):
        dot = sum(v * b.get(w, 0.0) for w, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    job_vec = vector(docs[0])
    return [round(cosine(job_vec, vector(d)) * 100, 1) for d in docs[1:]]


def semantic_scores(job_description, texts):
    """Returns (list of 0-100 scores, name of the method used)."""

    if not texts:
        return [], "none"

    model = _load_model()

    if model is not None:
        try:
            return _sbert_scores(model, job_description, texts), \
                "Sentence-BERT (%s)" % MODEL_NAME
        except Exception:
            pass

    return _tfidf_scores(job_description, texts), "TF-IDF cosine similarity"
