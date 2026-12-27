"""Tahap 1 - Prapemrosesan teks (Bahasa Indonesia).
Pipeline: cleaning -> case folding -> tokenisasi -> stopword removal -> stemming (Sastrawi).
Fungsi preprocess() dipakai SAMA PERSIS untuk dokumen dan query supaya konsisten.
"""
import re
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Stopword bawaan Sastrawi + stopword khusus domain berita ANTARA.
# Kata khusus ini muncul hampir di semua berita sehingga tidak membedakan dokumen (IDF ~ 0).
CUSTOM_STOPWORDS = {
    "antara", "jakarta", "dikutip", "kata", "ujar", "ucap", "sebut", "menurut",
    "liputan", "dilansir", "baca", "juga", "yang", "dari", "dalam", "pada",
}
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) | CUSTOM_STOPWORDS

_stemmer = StemmerFactory().create_stemmer()
_stem_cache = {}


def clean_text(text: str) -> str:
    """Normalisasi: buang URL, tag HTML, byline kantor berita, karakter non-huruf/angka."""
    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)          # URL
    text = re.sub(r"<[^>]+>", " ", text)                        # tag HTML
    text = re.sub(r"^\s*[A-Za-z .]+\(ANTARA\)\s*-?\s*", " ", text)  # byline "Jakarta (ANTARA) -"
    text = re.sub(r"[‘’“”\"'`]", " ", text)  # tanda kutip
    text = re.sub(r"[^0-9a-zA-Z\s]", " ", text)                 # tanda baca/simbol
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str):
    return text.split()


def stem(token: str) -> str:
    if token not in _stem_cache:
        _stem_cache[token] = _stemmer.stem(token)
    return _stem_cache[token]


def preprocess(text: str, do_stem: bool = True):
    """Mengembalikan list token hasil prapemrosesan."""
    text = clean_text(text).lower()                      # case folding
    tokens = tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS]   # stopword removal
    tokens = [t for t in tokens if (len(t) > 1 and not t.isdigit()) or (t.isdigit() and len(t) == 4)]  # buang angka pendek, simpan tahun
    if do_stem:
        tokens = [stem(t) for t in tokens]
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def load_and_clean(path: str) -> pd.DataFrame:
    """Penanganan nilai kosong dan duplikat."""
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.dropna(subset=["doc_id", "title", "url", "content"])
    df = df[df["content"].astype(str).str.strip() != ""]
    n_kosong = n0 - len(df)
    df = df.drop_duplicates(subset="url")
    df = df.drop_duplicates(subset="content")
    df = df.drop_duplicates(subset="title")
    df = df.reset_index(drop=True)
    print(f"Awal: {n0} | dibuang (kosong/duplikat): {n0 - len(df)} (kosong: {n_kosong}) | akhir: {len(df)}")
    return df


def build_preprocessed(in_path: str, out_path: str) -> pd.DataFrame:
    df = load_and_clean(in_path)
    # judul diberi bobot ekstra dengan digabung ke teks (judul + isi)
    df["text_full"] = df["title"].astype(str) + ". " + df["content"].astype(str)
    df["tokens"] = df["text_full"].apply(preprocess)
    df["clean_text"] = df["tokens"].apply(" ".join)
    df["doc_len"] = df["tokens"].apply(len)
    df.drop(columns=["tokens"]).to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    build_preprocessed("data/dataset_crawling_ir.csv", "data/dataset_preprocessed.csv")
