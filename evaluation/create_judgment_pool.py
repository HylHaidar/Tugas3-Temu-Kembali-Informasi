"""Buat kandidat penilaian manual dari hasil BM25, TF-IDF, Semantic, dan regex Tugas 2."""
import sys, re, pandas as pd
sys.path.insert(0, "src")
from search_engine import SearchEngine
from semantic_search import SemanticSearch

queries = pd.read_csv("evaluation/queries.csv")
raw = pd.read_csv("data/dataset_crawling_ir.csv", dtype={"doc_id": str})
lex = SearchEngine(); sem = SemanticSearch()
lead = (raw.title.fillna("") + " " + raw.content.fillna("").str[:400]).str.lower()
rows=[]
for _, q in queries.iterrows():
    pool={}
    for method in ("bm25", "tfidf"):
        hits,_=lex.search(q["query"],method,30)
        for x in hits: pool[str(x["doc_id"])]=method
    for x in sem.search(q["query"],30): pool[str(x["doc_id"])]=pool.get(str(x["doc_id"]),"")+"+semantic"
    # Kandidat regex Tugas 2 ditambahkan agar dokumen relevan yang tidak masuk Top-30 berpeluang dinilai.
    for idx,d in raw.iterrows():
        groups=str(q.pola_regex).split(";")
        if all(re.search(g,str(lead.iloc[idx])) for g in groups): pool.setdefault(str(d.doc_id),"regex_candidate")
    for did,source in pool.items():
        d=raw.loc[raw.doc_id.astype(str)==did].iloc[0]
        rows.append({"qid":q.qid,"query":q["query"],"doc_id":did,"title":d.title,"url":d.url,"candidate_source":source,"relevance":"","catatan_penilaian":""})
out=pd.DataFrame(rows).sort_values(["qid","doc_id"])
out.to_csv("evaluation/qrels_template_pooled.csv",index=False)
print(f"Dibuat {len(out)} pasangan query-dokumen untuk penilaian manual.")
print("Isi relevance: 1=relevan, 0=tidak relevan; simpan sebagai evaluation/qrels.csv")
