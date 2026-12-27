"""Tahap 5 - BM25 (implementasi manual, varian Okapi/Lucene).

IDF(t)  = ln( (N - df + 0.5) / (df + 0.5) + 1 )
skor    = sum_t IDF(t) * tf*(k1+1) / ( tf + k1*(1 - b + b*|d|/avgdl) )
k1 mengatur TF saturation, b mengatur normalisasi panjang dokumen.
"""
import math
from collections import Counter, defaultdict


class BM25Model:
    def __init__(self, index, doc_len, N, avgdl, k1=1.2, b=0.75):
        self.index, self.doc_len, self.N, self.avgdl, self.k1, self.b = index, doc_len, N, avgdl, k1, b
        self.idf = {t: math.log((N - v["df"] + 0.5) / (v["df"] + 0.5) + 1) for t, v in index.items()}

    def term_score(self, tf, dl, idf):
        return idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))

    def search(self, q_tokens, k=10):
        scores = defaultdict(float)
        for t in set(q_tokens):          # BM25 klasik: tiap term query dihitung sekali
            if t not in self.index:
                continue
            for did, tf in self.index[t]["postings"].items():
                scores[did] += self.term_score(tf, self.doc_len[did], self.idf[t])
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:k]
