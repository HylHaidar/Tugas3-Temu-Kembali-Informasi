"""Evaluasi BM25, Semantic Search, Hybrid menggunakan qrels manual.
Format qrels.csv: qid,doc_id,relevance (1 relevan, 0 tidak relevan).
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"src")
from search_engine import SearchEngine
from semantic_search import SemanticSearch
from hybrid_search import hybrid_results

K=5
queries=pd.read_csv("evaluation/queries.csv")
qrels=pd.read_csv("evaluation/qrels.csv")
if qrels.empty or qrels.relevance.isna().any():
    raise SystemExit("Lengkapi evaluation/qrels.csv: setiap pasangan query-dokumen yang dinilai harus memiliki relevance 1 atau 0.")
qrels["doc_id"]=qrels.doc_id.astype(str)
lex=SearchEngine(); sem=SemanticSearch()
def metrics(ranked, relevant, k=K):
    top=ranked[:k]; hits=[1 if d in relevant else 0 for d in top]
    p=sum(hits)/k; r=sum(hits)/len(relevant) if relevant else 0.0
    rr=next((1/(i+1) for i,h in enumerate(hits) if h),0.0)
    ap=0.0; found=0
    for i,h in enumerate(hits,1):
        if h: found+=1; ap+=found/i
    ap=ap/len(relevant) if relevant else 0.0
    return p,r,rr,ap
rows=[]
for _,q in queries.iterrows():
    rel=set(qrels.loc[(qrels.qid==q.qid)&(qrels.relevance==1),"doc_id"])
    if not rel: print(f"PERINGATAN: {q.qid} belum memiliki dokumen relevan.")
    bm,_=lex.search(q["query"],"bm25",len(lex.df))
    se=sem.search(q["query"],len(sem.df))
    hy=hybrid_results(bm,se,top_k=K)
    rankings={"BM25":[str(x["doc_id"]) for x in bm],"Semantic":[str(x["doc_id"]) for x in se],"Hybrid_RRF":[str(x["doc_id"]) for x in hy]}
    for method,ranked in rankings.items():
        p,r,mrr,mapv=metrics(ranked,rel)
        rows.append({"qid":q.qid,"query":q["query"],"method":method,"n_relevant":len(rel),f"P@{K}":p,f"R@{K}":r,"MRR":mrr,"AP":mapv})
df=pd.DataFrame(rows); df.to_csv("evaluation/hasil_evaluasi_tugas3_per_query.csv",index=False)
summary=df.groupby("method")[[f"P@{K}",f"R@{K}","MRR","AP"]].mean().reset_index().rename(columns={"AP":"MAP"})
summary.to_csv("evaluation/hasil_evaluasi_tugas3_ringkasan.csv",index=False)
print(summary.to_string(index=False))
