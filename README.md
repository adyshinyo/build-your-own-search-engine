# Build Your Own Search Engine

Mesin pencari dari nol, Python murni tanpa library eksternal: tokenizer
Bahasa Indonesia, inverted index dengan posisi, ranking BM25 dan TF-IDF,
query AND/OR/frasa.

Bagian dari seri *build-your-own-x*: belajar dengan membangun ulang.

## Cara jalan

```bash
python3 examples/demo_search.py   # demo: indeks 6 dokumen, 6 query
python3 -m unittest discover -s tests -v
```

## Pakai sendiri

```python
from search_engine import SearchEngine

engine = SearchEngine()
engine.add_document("batik", "Mega mendung motif batik khas Cirebon",
                    title="Batik Mega Mendung")
engine.add_document("kopi", "Minum kopi di kafe saat hujan",
                    title="Kopi Hujan")

for hasil in engine.search('"mega mendung"'):
    print(hasil.score, hasil.title, hasil.snippet)
```

## Sintaks query

| Query | Arti |
|---|---|
| `kopi hujan` | salah satu boleh (OR), cocok dua-duanya naik ke atas |
| `kopi AND hujan` | dua-duanya wajib ada |
| `batik OR teh` | salah satu wajib ada |
| `"mega mendung"` | frasa: kata harus berurutan persis |
| `"mega mendung" cirebon` | frasa wajib, kata lain menaikkan skor |

## Cara kerjanya

1. **Tokenize** — teks jadi kata huruf kecil, tanda baca dibuang, stopword
   Bahasa Indonesia (`yang`, `dan`, `di`, ...) disaring karena hampir
   tidak pernah membedakan dokumen.
2. **Inverted index** — bukan dokumen -> kata, tapi kata -> dokumen:
   `{"kopi": {"kopi-hujan": [0, 2]}}`. Angka itu posisi kata, disimpan
   supaya pencarian frasa tinggal mengecek posisi yang berurutan.
3. **Ranking BM25** — skor kata naik dengan frekuensi tapi jenuh
   (`kopi` x10 tidak sepuluh kali `kopi` x1), kata langka berbobot lebih
   besar daripada kata umum (IDF), dan dokumen panjang dihukum karena
   kata lebih mudah muncul di sana. TF-IDF tersedia sebagai pembanding
   lewat `search(query, scoring="tfidf")`.

Dokumen bisa diganti (`add_document` dengan id yang sama), dihapus
(`remove_document`), dan index disimpan/dimuat sebagai JSON
(`save`/`load`).

## Batasan jujur

- Semua di memori; tidak ada segment, merge, atau index di disk seperti
  Lucene/Elasticsearch.
- Tanpa stemming: `minum`, `meminum`, dan `diminum` dianggap tiga kata
  berbeda. Stemmer Bahasa Indonesia (mis. Sastrawi) langkah berikutnya
  yang wajar.
- Query boolean sederhana: AND mengikat kata di sekitarnya, tanpa kurung
  dan tanpa NOT.
- Snippet potongan teks di sekitar kata pertama yang cocok, tanpa
  highlight.

## Lisensi

MIT — lihat [LICENSE](LICENSE).
