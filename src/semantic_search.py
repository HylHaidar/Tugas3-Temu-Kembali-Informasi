"""Semantic Search berbasis Sentence Transformers untuk koleksi berita Indonesia."""
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

class SemanticSearch:
    def __init__(self, csv_path="data/dataset_crawling_ir.csv", model_name=DEFAULT_MODEL, batch_size=32, cache_dir="embeddings"):
        self.df = pd.read_csv(csv_path).dropna(subset=["doc_id", "title", "content"]).copy()
        self.df["doc_id"] = self.df["doc_id"].astype(str)
        self.df["text_full"] = self.df["title"].fillna("").astype(str) + ". " + self.df["content"].fillna("").astype(str)
        self.model_name, self.batch_size = model_name, batch_size
        self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True, exist_ok=True)
        safe = model_name.replace("/", "_").replace(":", "_")
        self.emb_path = self.cache_dir / f"doc_embeddings_{safe}.npy"
        self.ids_path = self.cache_dir / f"doc_ids_{safe}.csv"
        self.model = SentenceTransformer(model_name)
        self.embeddings = self._load_or_encode()
        self.id_to_row = {d:i for i,d in enumerate(self.df.doc_id.tolist())}

    def _load_or_encode(self):
        if self.emb_path.exists() and self.ids_path.exists():
            saved_ids = pd.read_csv(self.ids_path)["doc_id"].astype(str).tolist()
            if saved_ids == self.df.doc_id.tolist():
                return np.load(self.emb_path)
        # Model multilingual MiniLM memiliki batas panjang input. Dokumen panjang
        # dipecah menjadi chunk agar bagian isi setelah awal artikel tetap terwakili.
        chunk_texts, owners = [], []
        for row_idx, row in self.df.iterrows():
            title = str(row.title)
            words = str(row.content).split()
            chunks = [words[i:i+90] for i in range(0, max(1, len(words)), 90)]
            if not chunks: chunks = [[]]
            for chunk in chunks:
                chunk_texts.append(title + ". " + " ".join(chunk))
                owners.append(row_idx)
        chunk_emb = self.model.encode(chunk_texts, batch_size=self.batch_size,
            show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
        sums = np.zeros((len(self.df), chunk_emb.shape[1]), dtype=np.float32)
        counts = np.zeros(len(self.df), dtype=np.int32)
        for owner, vector in zip(owners, chunk_emb):
            pos = self.df.index.get_loc(owner)
            sums[pos] += vector; counts[pos] += 1
        emb = sums / np.maximum(counts[:, None], 1)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)
        np.save(self.emb_path, emb)
        pd.DataFrame({"doc_id":self.df.doc_id}).to_csv(self.ids_path,index=False)
        return emb

    def search(self, query, k=5):
        query = str(query).strip()
        if not query: return []
        qv = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        # Embedding dinormalisasi; dot product setara cosine similarity.
        scores = self.embeddings @ qv
        order = np.argsort(-scores, kind="stable")[:k]
        results=[]
        for rank, idx in enumerate(order, 1):
            row=self.df.iloc[int(idx)]
            content=str(row.content)
            results.append({"rank":rank,"doc_id":str(row.doc_id),"title":row.title,
                "url":row.url,"score":float(scores[idx]),"snippet":content[:420].strip()+("..." if len(content)>420 else "")})
        return results
