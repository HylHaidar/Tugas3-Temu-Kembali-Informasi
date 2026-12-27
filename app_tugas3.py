import sys
sys.path.insert(0,"src")
import streamlit as st
from search_engine import SearchEngine
from semantic_search import SemanticSearch, DEFAULT_MODEL
from hybrid_search import hybrid_results

st.set_page_config(page_title="ANTARA Premier League Search",layout="wide")
st.title("Sistem Temu Kembali Informasi — Premier League")
st.caption("500 artikel ANTARA News | BM25 · Semantic Search · Hybrid RRF")
@st.cache_resource
def lexical(): return SearchEngine()
@st.cache_resource
def semantic(): return SemanticSearch()
query=st.text_input("Masukkan pertanyaan atau topik berita",placeholder="contoh: pemain yang pindah ke Chelsea pada bursa transfer")
c1,c2=st.columns(2)
method=c1.selectbox("Metode pencarian",["Semantic Search","BM25","Hybrid Search (BM25 + Semantic)"])
k=c2.selectbox("Jumlah hasil",[5,10,20],index=0)
if query.strip():
    with st.spinner("Menelusuri koleksi berita..."):
        if method=="BM25": rows,_=lexical().search(query,"bm25",k)
        elif method=="Semantic Search": rows=semantic().search(query,k)
        else:
            bm,_=lexical().search(query,"bm25",max(k,50))
            sem=semantic().search(query,max(k,50))
            rows=hybrid_results(bm,sem,k)
    st.subheader(f"{len(rows)} hasil teratas")
    if not rows: st.info("Belum ditemukan dokumen. Coba rumusan query lain.")
    for r in rows:
        st.markdown(f"**{r['rank']}. [{r['title']}]({r['url']})**")
        st.caption(f"ID: {r['doc_id']} · Skor: {r['score']:.5f}")
        st.write(r["snippet"])
        st.divider()
else:
    st.info("Masukkan query untuk memulai pencarian.")
st.caption(f"Model embedding: {DEFAULT_MODEL}. Skor semantic adalah cosine similarity; skor BM25 dan RRF memiliki skala berbeda dan tidak dibandingkan langsung.")
