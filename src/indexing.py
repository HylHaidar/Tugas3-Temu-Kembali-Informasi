"""Tahap 2 - Inverted index: term -> postings list {doc_id: TF}, plus DF dan panjang dokumen."""
import json
from collections import defaultdict, Counter


def build_inverted_index(doc_ids, token_lists):
    postings = defaultdict(dict)          # term -> {doc_id: tf}
    doc_len = {}
    for did, toks in zip(doc_ids, token_lists):
        doc_len[did] = len(toks)
        for term, tf in Counter(toks).items():
            postings[term][did] = tf
    index = {t: {"df": len(p), "postings": p} for t, p in postings.items()}
    return index, doc_len


def save_index(index, doc_len, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"N": len(doc_len), "avgdl": sum(doc_len.values()) / len(doc_len),
                   "doc_len": doc_len, "index": index}, f, ensure_ascii=False)


def load_index(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["index"], d["doc_len"], d["N"], d["avgdl"]
