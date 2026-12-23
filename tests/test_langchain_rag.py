"""Optional integration checks using local fixtures only."""

import importlib.util
import os
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("langchain"), "Requires the langchain extra")
class LangChainTests(unittest.TestCase):
    def test_offline_pipeline(self):
        from financial_research_ai.langchain_rag.__main__ import check

        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            check()

    def test_page_metadata(self):
        from langchain_core.documents import Document

        from financial_research_ai.langchain_rag.chain import split_pages

        pages = [Document(page_content="revenue " * 300, metadata={"page": 3, "source": "a.pdf"})]
        chunks = split_pages(pages)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.metadata["page"], 3)
            self.assertEqual(chunk.metadata["source"], "a.pdf")
            self.assertLessEqual(len(chunk.page_content.split()), 200)

    def test_adapter_configuration(self):
        from financial_research_ai.langchain_rag.models import openai_models

        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}):
            embeddings, chat = openai_models()
        self.assertEqual(embeddings.model, "text-embedding-3-small")
        self.assertEqual(chat.model_name, "gpt-6.1-terra")

    def test_layout_adapter(self):
        from pathlib import Path
        from langchain_core.documents import Document
        from financial_research_ai.langchain_rag.loader import load_pages

        path = Path("reports") / "sample.pdf"
        with patch("langchain_community.document_loaders.PyPDFLoader") as loader:
            loader.return_value.load.return_value = [
                Document(page_content="  Income    4,795.5\n", metadata={"page": 5})
            ]
            doc, = load_pages(path)
        loader.assert_called_once_with(str(path), mode="page", extraction_mode="layout")
        self.assertEqual(doc.metadata, {"source": "sample.pdf", "page": 6})
        self.assertEqual(doc.page_content, "Income    4,795.5")

    def test_splitter_comparison(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from langchain_core.documents import Document
        from financial_research_ai.langchain_rag.compare import compare

        text = "Annual results " * 80 + "\n\n" + "Sales growth " * 80
        doc = Document(page_content=text, metadata={"page": 1, "source": "sample.pdf"})
        with patch("financial_research_ai.langchain_rag.compare.load_pages", return_value=[doc]):
            with redirect_stdout(StringIO()) as output:
                compare(Path("sample.pdf"), 1)
            self.assertIn("original 2 | recursive 2", output.getvalue())
            self.assertIn("overlap 0/1", output.getvalue())
            with self.assertRaisesRegex(ValueError, "Choose a page"):
                compare(Path("sample.pdf"), 0)

    def test_word_splitter_repeated_text(self):
        from langchain_core.documents import Document
        from financial_research_ai.langchain_rag.splitter import split_pages

        text = "income " * 450
        doc = Document(page_content=text, metadata={"page": 6, "source": "toyota.pdf"})
        chunks = split_pages([doc])
        self.assertEqual(chunks, split_pages([doc], "words"))
        self.assertEqual([len(c.page_content.split()) for c in chunks], [200, 200, 110])
        self.assertEqual([c.metadata["start_index"] for c in chunks], [0, 1190, 2380])
        self.assertTrue(all(c.metadata["page"] == 6 for c in chunks))

    def test_token_splitter_offsets_without_network(self):
        from langchain_core.documents import Document
        from financial_research_ai.langchain_rag.splitter import split_pages

        text = " ".join(str(i) for i in range(400))
        doc = Document(page_content=text, metadata={"page": 2})
        with patch("financial_research_ai.langchain_rag.splitter.encoding") as enc:
            enc.return_value.encode_ordinary.side_effect = list
            chunks = split_pages([doc], "tokens")
        end = 0
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            start = chunk.metadata["start_index"]
            self.assertLessEqual(len(chunk.page_content), 400)
            self.assertLessEqual(end - start, 60)
            self.assertFalse(text[end:start].strip())
            end = start + len(chunk.page_content)
            self.assertEqual(text[start:end], chunk.page_content)
        self.assertEqual(end, len(text))

    def test_compare_all_units(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from langchain_core.documents import Document
        from financial_research_ai.langchain_rag.compare import compare_budgets

        doc = Document(page_content="Profit 123", metadata={"page": 1})
        with patch("financial_research_ai.langchain_rag.compare.load_pages", return_value=[doc]), \
                patch("financial_research_ai.langchain_rag.splitter.encoding") as enc, \
                redirect_stdout(StringIO()) as output:
            enc.return_value.encode_ordinary.side_effect = list
            compare_budgets([Path("sample.pdf")], 1)
        for mode in ("original", "characters", "words", "tokens"):
            self.assertIn(f"{mode} p1 #1 [0,10) 2w 10t", output.getvalue())

    def test_chroma_batch_resume(self):
        from langchain_core.documents import Document
        from langchain_core.embeddings import DeterministicFakeEmbedding
        from financial_research_ai.langchain_rag.chain import temporary_store
        from financial_research_ai.langchain_rag.vectorstore import index_documents

        docs = {str(i): Document(page_content=f"Revenue {i}", metadata={"page": i+1})
                for i in range(33)}
        store = temporary_store(DeterministicFakeEmbedding(size=16))
        self.addCleanup(store.delete_collection)
        with patch("financial_research_ai.langchain_rag.vectorstore.token_count", return_value=2):
            with patch.object(store, "add_documents", wraps=store.add_documents) as add:
                self.assertEqual(index_documents(store, docs), 33)
                self.assertEqual(add.call_count, 2)
                self.assertEqual(index_documents(store, docs), 0)
                self.assertEqual(add.call_count, 2)
                docs["1"].page_content = "Changed"
                with self.assertRaisesRegex(ValueError, "differs"):
                    index_documents(store, docs)
                self.assertEqual(add.call_count, 2)

    def test_cosine_search(self):
        from unittest.mock import Mock
        from uuid import uuid4
        from chromadb.config import Settings
        from langchain_chroma import Chroma
        from financial_research_ai.langchain_rag.retriever import search

        model = Mock()
        model.embed_query.return_value = [1., 0.]
        model.embed_documents.return_value = [[0., 1.], [-1., 0.], [1., 0.]]
        store = Chroma(collection_name=f"test-{uuid4().hex}", embedding_function=model,
                       collection_metadata={"hnsw:space": "cosine"},
                       client_settings=Settings(anonymized_telemetry=False))
        self.addCleanup(store.delete_collection)
        ids = ["orthogonal", "opposite", "same"]
        store.add_texts(ids, ids=ids)
        hits, exact = search(store, model, " profit ", 3, verify=True)
        model.embed_query.assert_called_once_with("profit")
        self.assertEqual(exact, ["same", "orthogonal", "opposite"])
        self.assertEqual([doc.id for doc, _ in hits], exact)
        for (_, score), expected in zip(hits, [1, 0, -1], strict=True):
            self.assertAlmostEqual(score, expected, places=5)
        with patch.object(store, "get", side_effect=AssertionError):
            hits, exact = search(store, model, "profit", 1)
            self.assertIsNone(exact)
            self.assertEqual([doc.id for doc, _ in hits], ["same"])

    def test_invalid_search(self):
        from unittest.mock import Mock
        from financial_research_ai.langchain_rag.retriever import search

        model = Mock()
        for question, k in [(" ", 1), ("profit", 0), ("profit", -1)]:
            with self.assertRaises(ValueError):
                search(None, model, question, k)
        model.embed_query.assert_not_called()

    def test_cited_chain(self):
        from unittest.mock import Mock
        from langchain_core.documents import Document
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda
        from financial_research_ai.langchain_rag.ask import build_ask_chain, render_response

        store, embeddings = Mock(), Mock()
        embeddings.embed_query.return_value = [1., 0.]
        doc = Document(id="a", page_content="Profit fell", metadata={"source": "a.pdf", "page": 6})
        store.similarity_search_by_vector_with_relevance_scores.return_value = [(doc, 0.2)]

        def respond(prompt, text):
            self.assertTrue(text["format"]["strict"])
            content = prompt.to_messages()[-1].content
            for value in ("Why?", "Profit fell", '"id": 1', '"page": 6'):
                self.assertIn(value, content)
            return AIMessage(content='{"statements":[{"text":"Profit fell","ids":[1]}],"incomplete":true}')

        chain = build_ask_chain(store, embeddings, RunnableLambda(respond), 1)
        answer = render_response(chain.invoke("Why?"))
        self.assertIn("Profit fell [a.pdf, PDF p. 6]", answer)
        self.assertIn("partially", answer)
        embeddings.embed_query.assert_called_once_with("Why?")
        store.similarity_search_by_vector_with_relevance_scores.assert_called_once_with([1., 0.], k=1)
        store.similarity_search_by_vector_with_relevance_scores.return_value = []
        with self.assertRaisesRegex(ValueError, "No passages"):
            chain.invoke("Why?")

    def test_citation_validation(self):
        import json
        from langchain_core.messages import AIMessage
        from financial_research_ai.langchain_rag.ask import render_response

        def render(statements):
            message = AIMessage(content=json.dumps({"statements": statements, "incomplete": True}))
            return render_response({"response": message, "hits": [None]})

        self.assertIn("not contain enough evidence", render([]))
        for ids in ([], [0], [2], [True]):
            with self.assertRaisesRegex(ValueError, "citation"):
                render([{"text": "Unsupported claim", "ids": ids}])

    def test_page_ranking_counts_duplicates_once(self):
        from financial_research_ai.langchain_rag.benchmark import page_metrics

        a, b = ("2025.pdf", 6), ("2026.pdf", 6)
        metrics = page_metrics([a, a, b, b], [b, ("2026.pdf", 9)])
        self.assertEqual(metrics["precision"], 1/4)
        self.assertEqual(metrics["recall"], 1/2)
        self.assertEqual(metrics["reciprocal_rank"], 1/3)
        self.assertEqual(page_metrics([a], []), {})

    def test_benchmark_page_alignment(self):
        import sqlite3
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from financial_research_ai.langchain_rag.benchmark import labels

        with TemporaryDirectory() as folder:
            db = Path(folder) / "test.sqlite3"
            connection = sqlite3.connect(db)
            try:
                connection.execute("CREATE TABLE embeddings(chunk_id, source, page)")
                connection.execute("INSERT INTO embeddings VALUES ('x','a.pdf',2),('y','a.pdf',2)")
                connection.commit()
            finally:
                connection.close()
            store = Mock()
            cases = [{"relevant": ["x", "y"]}]
            store.get.return_value = {"metadatas": [{"source": "a.pdf", "page": 2}]}
            self.assertEqual(labels(db, store, cases), [[("a.pdf", 2)]])
            store.get.return_value = {"metadatas": [{"source": "b.pdf", "page": 2}]}
            with self.assertRaisesRegex(ValueError, "different PDF pages"):
                labels(db, store, cases)

    def test_langchain_benchmark_retrieval_only(self):
        from unittest.mock import Mock
        from financial_research_ai.langchain_rag.benchmark import measure

        args = Mock(retrieval_only=True)
        retrieval, generation = Mock(), Mock()
        retrieval.invoke.return_value = {"hits": [Mock(source="a", page=1, chunk_id="lc42")]}
        with patch("financial_research_ai.langchain_rag.benchmark.token_count", return_value=3):
            row = measure("langchain", None, args, {"question": "Q", "reference": "A"},
                          [("a", 1)], retrieval, generation)
        generation.invoke.assert_not_called()
        self.assertEqual(row["metrics"]["recall"], 1)
        self.assertEqual(row["app_usd"], 0.00000006)
        self.assertEqual(row["judge_usd"], 0)
