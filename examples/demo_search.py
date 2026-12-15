"""Demo MiniSearch: indeks dokumen kecil soal Cirebon, lalu cari."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from search_engine import SearchEngine

DOKUMEN = [
    ("batik", "Batik Mega Mendung",
     "Mega mendung adalah motif batik khas Cirebon, awan biru berlapis "
     "yang melambangkan kesabaran dan ketenangan."),
    ("keraton", "Keraton Kanoman",
     "Keraton Kanoman di Cirebon menyimpan kereta Paksi Naga Liman, "
     "gabungan garuda, naga, dan gajah."),
    ("kopi", "Kopi Hujan",
     "Pria muda minum kopi di kafe saat hujan deras, uap naik dari mug, "
     "croissant di meja kayu."),
    ("empal", "Empal Gentong",
     "Empal gentong adalah soto daging khas Cirebon yang dimasak dalam "
     "gentong tanah liat dengan kuah santan kuning."),
    ("shift", "Shift Malam",
     "Satpam bank berjaga shift malam dari tengah malam sampai pagi, "
     "kopi membantu tetap terjaga."),
    ("musik", "Musik Cadas",
     "Cupumanik dan Superman Is Dead mengiringi perjalanan pulang, "
     "cadas dulu galau belakangan."),
]


def main():
    engine = SearchEngine()
    for doc_id, title, text in DOKUMEN:
        engine.add_document(doc_id, text, title=title)

    stats = engine.stats()
    print(f"Terindeks: {stats['documents']} dokumen, "
          f"{stats['terms']} kata unik, "
          f"rata-rata {stats['avg_doc_length']:.1f} kata/dokumen\n")

    for query in ["kopi", "kopi AND hujan", '"mega mendung"',
                  "cirebon", "batik OR empal", "kereta naga"]:
        print(f"Query: {query}")
        for rank, result in enumerate(engine.search(query), start=1):
            print(f"  {rank}. [{result.score:5.2f}] {result.title} "
                  f"-- {result.snippet}")
        print()


if __name__ == "__main__":
    main()
