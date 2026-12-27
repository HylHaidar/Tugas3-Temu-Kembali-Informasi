"""Hybrid Search menggunakan Reciprocal Rank Fusion (RRF)."""
def reciprocal_rank_fusion(ranked_lists, k=60, top_k=5):
    scores={}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            did=str(item["doc_id"])
            scores[did]=scores.get(did,0.0)+1.0/(k+rank)
    return sorted(scores.items(), key=lambda x:(-x[1],x[0]))[:top_k]

def hybrid_results(bm25_rows, semantic_rows, top_k=5, rrf_k=60):
    fused=reciprocal_rank_fusion([bm25_rows,semantic_rows],k=rrf_k,top_k=top_k)
    lookup={str(x["doc_id"]):x for x in bm25_rows+semantic_rows}
    out=[]
    for rank,(did,score) in enumerate(fused,1):
        item=dict(lookup[did]); item.update(rank=rank,score=float(score),rrf_score=float(score))
        out.append(item)
    return out
