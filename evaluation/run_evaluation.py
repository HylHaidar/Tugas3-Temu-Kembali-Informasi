"""Tahap 7 - Evaluasi. Jalankan dari root: python evaluation/run_evaluation.py
Ground truth: dokumen relevan ditentukan dengan kriteria domain pada JUDUL + 400 karakter pertama isi
(lead berita) di teks MENTAH, sehingga tidak bergantung pada hasil tokenisasi/stemming/model ranking."""
import sys, json, re, math
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from search_engine import SearchEngine
from preprocessing import preprocess
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from boolean_retrieval import boolean_and, boolean_or

eng = SearchEngine()
raw = pd.read_csv("data/dataset_crawling_ir.csv").set_index("doc_id")
lead = (raw["title"] + " " + raw["content"].str[:400]).str.lower()
Q = pd.read_csv("evaluation/queries.csv")


def relevant_set(pola):
    groups = pola.split(";")
    return set(lead.index[lead.apply(lambda t: all(re.search(g, t) for g in groups))])


def prf(ret, rel, k):
    top = ret[:k]; hit = len(set(top) & rel)
    p = hit / k; r = hit / len(rel) if rel else 0
    f = 2 * p * r / (p + r) if p + r else 0
    return p, r, f


out = {"per_query": [], "k_values": [5, 10]}
rows = []
for _, q in Q.iterrows():
    rel = relevant_set(q.pola_regex)
    res = {"qid": q.qid, "query": q["query"], "n_rel": len(rel), "tokens": preprocess(q["query"])}
    tops = {}
    for m in ("tfidf", "bm25"):
        r, _ = eng.search(q["query"], m, 10)
        ids = [x["doc_id"] for x in r]; tops[m] = (ids, r)
        for k in (5, 10):
            p, rc, f = prf(ids, rel, k)
            res[f"{m}_P@{k}"], res[f"{m}_R@{k}"], res[f"{m}_F1@{k}"] = round(p, 3), round(rc, 3), round(f, 3)
        res[f"{m}_top5_titles"] = [(x["rank"], x["doc_id"], x["title"], x["score"], x["doc_id"] in rel) for x in r[:5]]
    a, b = tops["tfidf"][0], tops["bm25"][0]
    res["overlap@10"] = len(set(a) & set(b))
    res["overlap@5"] = len(set(a[:5]) & set(b[:5]))
    res["top1_same"] = a[:1] == b[:1]
    # panjang dokumen rata-rata top-5
    res["avg_len_top5_tfidf"] = round(float(np.mean([eng.doc_len[d] for d in a[:5]])), 1)
    res["avg_len_top5_bm25"] = round(float(np.mean([eng.doc_len[d] for d in b[:5]])), 1)
    out["per_query"].append(res)
    rows.append({k: v for k, v in res.items() if not isinstance(v, (list,))})
df = pd.DataFrame(rows)
df.to_csv("evaluation/hasil_evaluasi.csv", index=False)
summary = {c: round(df[c].mean(), 3) for c in df.columns if re.match(r"(tfidf|bm25)_(P|R|F1)@", c)}
out["summary"] = summary
out["avgdl"] = eng.avgdl; out["N"] = eng.N; out["vocab"] = len(eng.index)

# ---- verifikasi silang cosine manual vs scikit-learn
tv = TfidfVectorizer(analyzer=lambda s: s.split(), sublinear_tf=True, smooth_idf=False, norm="l2")
X = tv.fit_transform(eng.df["clean_text"])
ids = list(eng.df.index)
maxdiff = 0
for q in Q["query"]:
    qt = preprocess(q)
    qv = tv.transform([" ".join(qt)])
    sk = cosine_similarity(qv, X).ravel()
    manual = dict(eng.tfidf.search(qt, 500))
    for i, d in enumerate(ids):
        maxdiff = max(maxdiff, abs(sk[i] - manual.get(d, 0.0)))
out["sklearn_max_abs_diff"] = float(maxdiff)

# ---- contoh index
terms = ["chelsea", "liverpool", "haaland", "kontrak", "transfer", "isak", "slot"]
terms = [eng.index and t for t in terms]
idx_ex = {}
for t in ["chelsea", "liverpool", "haaland", "kontrak", "transfer", "isak", "cedera"]:
    st = preprocess(t)[0]
    v = eng.index.get(st)
    if v:
        top = sorted(v["postings"].items(), key=lambda x: -x[1])[:5]
        idx_ex[t] = {"stem": st, "df": v["df"], "postings_top_tf": top, "idf_tfidf": round(eng.tfidf.idf[st], 3), "idf_bm25": round(eng.bm25.idf[st], 3)}
out["index_examples"] = idx_ex

# ---- contoh boolean
bq = {"chelsea AND kontrak": len(boolean_and(eng.index, ["chelsea", "kontrak"])),
      "haaland OR isak": len(boolean_or(eng.index, ["haaland", "isak"]))}
bq["chelsea AND kontrak docs"] = sorted(boolean_and(eng.index, ["chelsea", "kontrak"]))[:8]
out["boolean"] = bq

# ---- contoh perhitungan TF-IDF (query Q5 "Haaland" dan Q2) pada 3 dokumen teratas
ex = {}
qt = preprocess("kontrak baru Manchester City")
ex["query_tokens"] = qt
ex["query_vec"] = {t: round(w, 3) for t, w in eng.tfidf.query_vector(qt).items()}
top3 = eng.tfidf.search(qt, 3)
ex["docs"] = []
for d, s in top3:
    vec = {t: round(eng.tfidf.doc_vec[d].get(t, 0), 3) for t in ex["query_vec"]}
    tfs = {t: eng.index[t]["postings"].get(d, 0) for t in ex["query_vec"] if t in eng.index}
    ex["docs"].append({"doc_id": d, "title": eng.df.loc[d, "title"], "len": eng.doc_len[d], "tf": tfs, "w": vec,
                       "norm": round(eng.tfidf.doc_norm[d], 3), "cosine": round(s, 4)})
out["tfidf_example"] = ex

# ---- analisis BM25: TF saturation dan panjang dokumen
b = eng.bm25
sat = []
for tf in [1, 2, 3, 5, 10, 20]:
    sat.append({"tf": tf, "bm25_part": round(tf * (b.k1 + 1) / (tf + b.k1 * (1 - b.b + b.b * 1.0)), 3), "tfidf_tf": round(1 + math.log(tf), 3), "raw_tf": tf})
out["saturation"] = sat
out["length_effect"] = [{"dl": int(dl), "ratio_to_avgdl": round(dl / eng.avgdl, 2),
                         "part_tf3": round(3 * (b.k1 + 1) / (3 + b.k1 * (1 - b.b + b.b * dl / eng.avgdl)), 3)} for dl in [100, 200, eng.avgdl, 400, 800]]
# sensitivitas k1,b
sens = []
from bm25 import BM25Model
for k1, bb in [(1.2, 0.75), (2.0, 0.75), (1.2, 0.0), (1.2, 1.0)]:
    m = BM25Model(eng.index, eng.doc_len, eng.N, eng.avgdl, k1, bb); ps = []
    for _, q in Q.iterrows():
        rel = relevant_set(q.pola_regex)
        ps.append(prf([d for d, _ in m.search(preprocess(q["query"]), 10)], rel, 5)[0])
    sens.append({"k1": k1, "b": bb, "meanP@5": round(float(np.mean(ps)), 3)})
out["sensitivity"] = sens

json.dump(out, open("outputs/results.json", "w"), ensure_ascii=False, indent=1, default=str)
print(df[["qid", "query", "n_rel", "tfidf_P@5", "bm25_P@5", "tfidf_R@5", "bm25_R@5", "tfidf_F1@5", "bm25_F1@5", "tfidf_P@10", "bm25_P@10", "overlap@10"]].to_string())
print(summary); print("sklearn diff", maxdiff); print(sens)
