"""Tahap 3-4 - TF-IDF, Vector Space Model, dan cosine similarity (implementasi manual).

TF      = 1 + ln(tf)            jika tf > 0, selain itu 0   (sublinear / log-scaled TF)
IDF     = ln(N / df) + 1
TF-IDF  = TF * IDF
Cosine  = (q . d) / (|q| |d|)
Rumus ini sama dengan TfidfVectorizer(sublinear_tf=True, smooth_idf=False) di scikit-learn,
sehingga bisa diverifikasi silang (lihat evaluation/run_evaluation.py).
"""
import math
from collections import Counter, defaultdict


class TFIDFModel:
    def __init__(self, index, N):
        self.index, self.N = index, N
        self.idf = {t: math.log(N / v["df"]) + 1 for t, v in index.items()}
        # vektor dokumen (sparse: doc_id -> {term: bobot}) dan norma
        self.doc_vec = defaultdict(dict)
        for t, v in index.items():
            for did, tf in v["postings"].items():
                self.doc_vec[did][t] = (1 + math.log(tf)) * self.idf[t]
        self.doc_norm = {d: math.sqrt(sum(w * w for w in vec.values())) for d, vec in self.doc_vec.items()}

    def query_vector(self, q_tokens):
        vec = {}
        for t, tf in Counter(q_tokens).items():
            if t in self.idf:  # term di luar vocabulary diabaikan
                vec[t] = (1 + math.log(tf)) * self.idf[t]
        return vec

    def search(self, q_tokens, k=10, candidates=None):
        q = self.query_vector(q_tokens)
        if not q:
            return []
        qnorm = math.sqrt(sum(w * w for w in q.values()))
        scores = defaultdict(float)
        for t, wq in q.items():                       # hanya dokumen kandidat dari postings list
            for did in self.index[t]["postings"]:
                scores[did] += wq * self.doc_vec[did][t]
        ranked = [(d, s / (qnorm * self.doc_norm[d])) for d, s in scores.items()]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked[:k]
