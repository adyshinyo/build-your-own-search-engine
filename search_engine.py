"""MiniSearch: mesin pencari dari nol, Python murni.

Tiga tahap mesin pencari sungguhan dalam satu file:

1. Tokenize  -- teks jadi daftar kata (huruf kecil, tanda baca dibuang,
                stopword Bahasa Indonesia disaring).
2. Index     -- inverted index: kata -> {dokumen: [posisi, ...]}.
                Posisi disimpan supaya pencarian frasa bisa dicek.
3. Ranking   -- BM25 (bawaan) atau TF-IDF. Kata langka berbobot lebih
                besar daripada kata umum, dokumen pendek tidak kalah
                hanya karena dokumen lain lebih panjang.

Sintaks query:
    kopi hujan              salah satu kata boleh (OR), yang cocok
                            dua-duanya biasanya naik ke atas
    kopi AND hujan          dua-duanya wajib ada
    batik OR teh            salah satu wajib ada
    "mega mendung"          frasa: kata harus berurutan persis
    "mega mendung" cirebon  frasa wajib, kata lain menaikkan skor

Tanpa library eksternal. Jalankan demo: python3 examples/demo_search.py
"""

import json
import math
import re
from dataclasses import dataclass

# Kata fungsi Bahasa Indonesia yang hampir tidak pernah membedakan dokumen.
STOPWORDS_ID = frozenset("""
yang dan di ke dari untuk dengan adalah ini itu pada dalam tidak akan
juga atau ada saya kami kita mereka dia ia anda bisa sudah telah lebih
sangat karena tetapi namun jika maka saat ketika setelah sebelum tentang
antara menjadi oleh sebagai secara tersebut para setiap hanya saja pun
lagi masih harus ingin mau dapat perlu seperti hingga sampai sejak bagi
tanpa atas bawah lain sama satu dua tiga nya lah kah
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text, remove_stopwords=True):
    """Pecah teks jadi token huruf kecil; buang stopword bila diminta."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS_ID]
    return tokens


@dataclass
class Result:
    doc_id: str
    score: float
    title: str
    snippet: str


class SearchEngine:
    """Inverted index + ranking BM25/TF-IDF di memori."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1          # saturasi frekuensi kata (BM25)
        self.b = b            # normalisasi panjang dokumen (BM25)
        self.index = {}       # kata -> {doc_id: [posisi, ...]}
        self.documents = {}   # doc_id -> {"title", "text", "length"}

    # -- indexing -------------------------------------------------------

    def add_document(self, doc_id, text, title=""):
        """Tambah dokumen; doc_id yang sama menggantikan yang lama."""
        if doc_id in self.documents:
            self.remove_document(doc_id)
        tokens = tokenize(text)
        for position, token in enumerate(tokens):
            self.index.setdefault(token, {}).setdefault(doc_id, []).append(position)
        self.documents[doc_id] = {
            "title": title, "text": text, "length": len(tokens),
        }

    def remove_document(self, doc_id):
        if doc_id not in self.documents:
            return False
        for token in set(tokenize(self.documents[doc_id]["text"])):
            postings = self.index.get(token, {})
            postings.pop(doc_id, None)
            if not postings:
                self.index.pop(token, None)
        del self.documents[doc_id]
        return True

    def stats(self):
        total = sum(d["length"] for d in self.documents.values())
        count = len(self.documents)
        return {
            "documents": count,
            "terms": len(self.index),
            "avg_doc_length": total / count if count else 0.0,
        }

    # -- scoring --------------------------------------------------------

    def _idf_bm25(self, df):
        n = len(self.documents)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _idf_tfidf(self, df):
        n = len(self.documents)
        return math.log((n + 1) / (df + 1)) + 1

    def _term_score(self, term, doc_id, scoring):
        postings = self.index.get(term, {})
        positions = postings.get(doc_id)
        if not positions:
            return 0.0
        tf = len(positions)
        df = len(postings)
        if scoring == "tfidf":
            return (1 + math.log(tf)) * self._idf_tfidf(df)
        # BM25: frekuensi jenuh (kopi x10 tidak 10x kopi x1) dan dokumen
        # panjang dihukum sebanding b, karena kata lebih mudah muncul.
        avg_len = self.stats()["avg_doc_length"] or 1.0
        doc_len = self.documents[doc_id]["length"]
        norm = 1 - self.b + self.b * doc_len / avg_len
        return self._idf_bm25(df) * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)

    # -- query ----------------------------------------------------------

    def _parse_query(self, query):
        """Pisah query jadi (kata_wajib, kata_opsional, frasa)."""
        phrases = []
        for phrase in re.findall(r'"([^"]*)"', query):
            tokens = tokenize(phrase)
            if tokens:
                phrases.append(tokens)
        rest = re.sub(r'"[^"]*"', " ", query)

        required, optional = set(), set()
        words = rest.split()
        for i, word in enumerate(words):
            if word in ("AND", "OR"):
                continue
            for token in tokenize(word):
                neighbours = {words[i - 1] if i else "",
                              words[i + 1] if i + 1 < len(words) else ""}
                if "AND" in neighbours:
                    required.add(token)
                else:
                    optional.add(token)
        optional -= required
        return required, optional, phrases

    def _phrase_docs(self, phrase):
        """Dokumen yang memuat frasa berurutan persis (cek posisi)."""
        first = self.index.get(phrase[0], {})
        matches = set()
        for doc_id, positions in first.items():
            starts = set(positions)
            for offset, token in enumerate(phrase[1:], start=1):
                later = set(self.index.get(token, {}).get(doc_id, []))
                starts = {p for p in starts if p + offset in later}
                if not starts:
                    break
            if starts:
                matches.add(doc_id)
        return matches

    def _snippet(self, doc_id, terms, width=80):
        text = self.documents[doc_id]["text"]
        lowered = text.lower()
        hits = [lowered.find(t) for t in terms if lowered.find(t) >= 0]
        if not hits:
            return text[:width]
        start = max(0, min(hits) - width // 3)
        snippet = text[start:start + width].strip()
        return ("..." if start else "") + snippet + \
               ("..." if start + width < len(text) else "")

    def search(self, query, limit=10, scoring="bm25"):
        if scoring not in ("bm25", "tfidf"):
            raise ValueError(f"scoring tidak dikenal: {scoring!r}")
        required, optional, phrases = self._parse_query(query)
        phrase_terms = {t for phrase in phrases for t in phrase}
        all_terms = required | optional | phrase_terms
        if not all_terms or not self.documents:
            return []

        # Kandidat: wajib memenuhi kata wajib + semua frasa; kalau tidak
        # ada yang wajib, cukup cocok salah satu kata opsional.
        candidates = None
        for term in required:
            docs = set(self.index.get(term, {}))
            candidates = docs if candidates is None else candidates & docs
        for phrase in phrases:
            docs = self._phrase_docs(phrase)
            candidates = docs if candidates is None else candidates & docs
        if candidates is None:
            candidates = set()
            for term in optional:
                candidates |= set(self.index.get(term, {}))

        results = []
        for doc_id in candidates:
            score = sum(self._term_score(t, doc_id, scoring)
                        for t in all_terms)
            if score > 0:
                results.append(Result(
                    doc_id=doc_id, score=score,
                    title=self.documents[doc_id]["title"],
                    snippet=self._snippet(doc_id, all_terms)))
        results.sort(key=lambda r: (-r.score, r.doc_id))
        return results[:limit]

    # -- persistence ------------------------------------------------------

    def save(self, path):
        """Simpan dokumen sebagai JSON; index dibangun ulang saat load."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.documents, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            documents = json.load(fh)
        engine = cls()
        for doc_id, doc in documents.items():
            engine.add_document(doc_id, doc["text"], title=doc["title"])
        return engine
