"""Tahap 6 - Mesin pencari: query -> preprocessing -> kandidat dari index -> scoring -> ranking -> top-k."""
import re
import pandas as pd
from preprocessing import preprocess
from indexing import build_inverted_index, save_index, load_index
from tfidf_retrieval import TFIDFModel
from bm25 import BM25Model


class SearchEngine:
    def __init__(self, pre_csv="data/dataset_preprocessed.csv", index_path="index/inverted_index.json", k1=1.2, b=0.75):
        self.df = pd.read_csv(pre_csv).set_index("doc_id")
        self.df["clean_text"] = self.df["clean_text"].fillna("")
        import os
        if not os.path.exists(index_path):
            toks = [t.split() for t in self.df["clean_text"]]
            idx, dl = build_inverted_index(list(self.df.index), toks)
            save_index(idx, dl, index_path)
        self.index, self.doc_len, self.N, self.avgdl = load_index(index_path)
        self.tfidf = TFIDFModel(self.index, self.N)
        self.bm25 = BM25Model(self.index, self.doc_len, self.N, self.avgdl, k1, b)

    def snippet(self, doc_id, q_raw, width=220):
        text = str(self.df.loc[doc_id, "content"])
        text = re.sub(r"^\s*[A-Za-z .]+\(ANTARA\)\s*-?\s*", "", text)
        words = [w for w in re.findall(r"\w+", q_raw.lower()) if len(w) > 2]
        pos = -1
        for w in words:
            m = re.search(re.escape(w), text, flags=re.I)
            if m and (pos == -1 or m.start() < pos):
                pos = m.start()
        start = max(0, pos - width // 3) if pos >= 0 else 0
        sn = text[start:start + width].strip()
        return ("..." if start > 0 else "") + sn + "..."

    def search(self, query, method="bm25", k=10):
        q_tokens = preprocess(query)
        if not q_tokens:
            return [], q_tokens
        ranked = self.bm25.search(q_tokens, k) if method == "bm25" else self.tfidf.search(q_tokens, k)
        rows = []
        for r, (did, s) in enumerate(ranked, 1):
            rows.append({"rank": r, "doc_id": did, "title": self.df.loc[did, "title"],
                         "url": self.df.loc[did, "url"], "score": round(s, 4),
                         "snippet": self.snippet(did, query)})
        return rows, q_tokens


def print_results(rows, q_tokens, method):
    print(f"\n[{method.upper()}] query token: {q_tokens}")
    if not rows:
        print("Tidak ada dokumen yang sesuai dengan query Anda.")
        return
    for r in rows:
        print(f"{r['rank']}. {r['title']}  (skor {r['score']})\n   {r['url']}\n   {r['snippet']}")


if __name__ == "__main__":
    eng = SearchEngine()
    print("Mesin pencari berita Premier League (ketik 'exit' untuk keluar)")
    while True:
        q = input("\nQuery: ").strip()
        if q.lower() in ("exit", "keluar"):
            break
        m = input("Metode [bm25/tfidf] (default bm25): ").strip() or "bm25"
        k = input("Top-k (default 5): ").strip()
        rows, toks = eng.search(q, m, int(k) if k.isdigit() else 5)
        print_results(rows, toks, m)
