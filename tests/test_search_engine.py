import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from search_engine import SearchEngine, tokenize, STOPWORDS_ID


def ids(results):
    return [r.doc_id for r in results]


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(tokenize("Kopi, Hujan! Di Kafe."),
                         ["kopi", "hujan", "kafe"])

    def test_indonesian_stopwords_removed(self):
        for word in ("yang", "dan", "di", "ke", "dari", "untuk", "adalah"):
            self.assertIn(word, STOPWORDS_ID)
        self.assertEqual(tokenize("kopi yang enak dan hangat"),
                         ["kopi", "enak", "hangat"])

    def test_numbers_kept(self):
        self.assertEqual(tokenize("BNI 46 Sumber"), ["bni", "46", "sumber"])

    def test_stopwords_can_be_kept(self):
        self.assertEqual(tokenize("kopi dan teh", remove_stopwords=False),
                         ["kopi", "dan", "teh"])


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine()
        self.engine.add_document("a", "kopi hujan kopi", title="Kopi Hujan")
        self.engine.add_document("b", "teh hangat di kafe", title="Teh")
        self.engine.add_document("c", "hujan deras semalam", title="Hujan")

    def test_inverted_index_positions(self):
        self.assertEqual(self.engine.index["kopi"]["a"], [0, 2])
        self.assertEqual(self.engine.index["hujan"]["c"], [0])

    def test_document_count_and_stats(self):
        stats = self.engine.stats()
        self.assertEqual(stats["documents"], 3)
        self.assertGreater(stats["terms"], 3)
        self.assertAlmostEqual(stats["avg_doc_length"], 3.0)

    def test_readd_same_id_replaces(self):
        self.engine.add_document("a", "susu cokelat")
        self.assertNotIn("a", self.engine.index.get("kopi", {}))
        self.assertEqual(ids(self.engine.search("susu")), ["a"])
        self.assertEqual(self.engine.stats()["documents"], 3)

    def test_remove_document(self):
        self.assertTrue(self.engine.remove_document("b"))
        self.assertFalse(self.engine.remove_document("b"))
        self.assertEqual(self.engine.search("teh"), [])


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine()
        self.engine.add_document(
            "kopi", "pria muda minum kopi di kafe saat hujan deras",
            title="Kopi Hujan")
        self.engine.add_document(
            "teh", "teh hangat dan gorengan di warung kopi",
            title="Warung")
        self.engine.add_document(
            "batik", "mega mendung batik khas cirebon warna biru",
            title="Batik")
        self.engine.add_document(
            "awan", "mega awan mendung menggantung di langit cirebon",
            title="Awan")

    def test_single_term(self):
        self.assertEqual(set(ids(self.engine.search("kopi"))),
                         {"kopi", "teh"})

    def test_unknown_term_empty(self):
        self.assertEqual(self.engine.search("rendang"), [])

    def test_empty_or_stopword_query_empty(self):
        self.assertEqual(self.engine.search(""), [])
        self.assertEqual(self.engine.search("yang dan di"), [])

    def test_default_or_ranks_both_terms_first(self):
        results = self.engine.search("kopi hujan")
        self.assertEqual(results[0].doc_id, "kopi")

    def test_and_requires_all_terms(self):
        self.assertEqual(ids(self.engine.search("kopi AND hujan")), ["kopi"])
        self.assertEqual(self.engine.search("kopi AND batik"), [])

    def test_or_operator(self):
        self.assertEqual(set(ids(self.engine.search("batik OR teh"))),
                         {"batik", "teh"})

    def test_phrase_requires_adjacency(self):
        self.assertEqual(ids(self.engine.search('"mega mendung"')), ["batik"])

    def test_phrase_plus_term(self):
        self.assertEqual(
            ids(self.engine.search('"mega mendung" cirebon')), ["batik"])

    def test_limit(self):
        self.assertEqual(len(self.engine.search("kopi OR hujan OR teh",
                                                limit=2)), 2)

    def test_result_has_title_score_snippet(self):
        result = self.engine.search("batik")[0]
        self.assertEqual(result.title, "Batik")
        self.assertGreater(result.score, 0)
        self.assertIn("batik", result.snippet.lower())

    def test_case_insensitive_query(self):
        self.assertEqual(set(ids(self.engine.search("KOPI"))),
                         {"kopi", "teh"})


class TestRanking(unittest.TestCase):
    def test_bm25_prefers_repeated_term_in_short_doc(self):
        engine = SearchEngine()
        engine.add_document("padat", "kopi kopi kopi")
        engine.add_document(
            "panjang",
            "kopi " + " ".join(f"kata{i}" for i in range(60)))
        engine.add_document("lain", "teh susu gula aren jahe")
        self.assertEqual(engine.search("kopi")[0].doc_id, "padat")

    def test_bm25_rare_term_beats_common_term(self):
        engine = SearchEngine()
        for i in range(10):
            engine.add_document(f"umum{i}", "kopi warung")
        engine.add_document("langka", "kopi mega")
        # 'mega' only exists in one doc; querying both should rank it first
        self.assertEqual(engine.search("kopi mega")[0].doc_id, "langka")

    def test_tfidf_scoring_available(self):
        engine = SearchEngine()
        engine.add_document("a", "kopi kopi hujan")
        engine.add_document("b", "kopi teh")
        results = engine.search("kopi", scoring="tfidf")
        self.assertEqual(results[0].doc_id, "a")
        self.assertTrue(all(r.score > 0 for r in results))

    def test_unknown_scoring_rejected(self):
        engine = SearchEngine()
        engine.add_document("a", "kopi")
        with self.assertRaises(ValueError):
            engine.search("kopi", scoring="pagerank")


class TestPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        engine = SearchEngine()
        engine.add_document("a", "mega mendung cirebon", title="Batik")
        engine.add_document("b", "kopi hujan kafe", title="Kopi")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.json")
            engine.save(path)
            loaded = SearchEngine.load(path)
        self.assertEqual(ids(loaded.search('"mega mendung"')), ["a"])
        self.assertEqual(loaded.search("kopi")[0].title, "Kopi")
        self.assertEqual(loaded.stats()["documents"], 2)


if __name__ == "__main__":
    unittest.main()
