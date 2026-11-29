"""Tests hors ligne : embeddings et LLM factices (aucune clé API nécessaire)."""

import io
import re
import zlib

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import FakeListChatModel
from reportlab.pdfgen import canvas

import rag


class BagOfWords(Embeddings):
    def embed_query(self, text):
        vector = [0.0] * 512
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1.0
        vector[0] += 1e-6
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def make_pdf(pages):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for lines in pages:
        for i, line in enumerate(lines):
            pdf.drawString(40, 800 - 14 * i, line)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


PAGES = [
    ["Introduction generale du cours de reseaux informatiques."],
    ["La photosynthese transforme la lumiere en energie chimique."],
    [],
    ["Le preavis de resiliation du contrat est de trois mois."],
]


@pytest.fixture
def index():
    idx = rag.PDFIndex(rag.load_pdf(make_pdf(PAGES)), BagOfWords())
    yield idx
    idx.close()


def test_page_numbers_are_kept():
    pages = rag.load_pdf(make_pdf(PAGES))
    assert [p.number for p in pages] == [1, 2, 3, 4]
    assert {d.metadata["page"] for d in rag.split_pages(pages)} == {1, 2, 4}


def test_retrieval_finds_the_right_page(index):
    sources = index.retrieve(["preavis de resiliation du contrat"], max_pages=2)
    assert sources[0].page.number == 4


def test_answer_cites_real_page(index):
    llm = FakeListChatModel(responses=["preavis resiliation contrat", "Trois mois [S1]."])
    answer = index.ask("Quel est le preavis de resiliation ?", llm)
    assert answer.found and answer.verified
    assert answer.text == "Trois mois **[p. 4]**."
    assert [s.page.number for s in answer.sources] == [4]


def test_not_found(index):
    llm = FakeListChatModel(responses=["capitale", rag.NOT_FOUND])
    answer = index.ask("Quelle est la capitale du Japon ?", llm)
    assert not answer.found and answer.sources == []


def test_answer_without_valid_source_is_flagged(index):
    llm = FakeListChatModel(responses=["preavis", "Six mois [S99]."])
    answer = index.ask("Preavis ?", llm)
    assert not answer.verified
    assert "S99" not in answer.text


@pytest.mark.parametrize("raw", ["A [S1, S2]", "A [S1][S2]", "A 【S1†L3-L5】【S2】"])
def test_citation_variants(raw):
    sources = [rag.Source(rag.Page(n, str(n), "x"), "x") for n in (7, 9)]
    text, cited = rag.format_citations(raw, sources)
    assert [s.page.number for s in cited] == [7, 9]
    assert "S1" not in text and "p. 7" in text and "p. 9" in text


def test_printed_page_label():
    assert rag.Page(5, "iii", "x").reference == "p. 5 (numérotée « iii »)"


def test_long_page_window_contains_match():
    # Phrases toutes différentes : des milliers de doublons exacts fausseraient la recherche.
    filler = "".join(f"remplissage numero {i} sans rapport. " for i in range(300))
    pages = [rag.Page(1, "1", filler + "Le mot secret est girafe. " + filler)]
    idx = rag.PDFIndex(pages, BagOfWords())
    excerpt = idx.retrieve(["mot secret girafe"])[0].excerpt
    idx.close()
    assert len(excerpt) == rag.MAX_PAGE_CHARS and "girafe" in excerpt


def test_large_document_is_indexed_in_batches():
    pages = [rag.Page(n, str(n), " ".join(f"page {n} ligne {i}" for i in range(60))) for n in range(1, 301)]
    progress = []
    idx = rag.PDFIndex(pages, BagOfWords(), on_progress=progress.append)
    assert idx.chunk_count > 600 and progress[-1] == 1.0
    idx.close()


def test_scanned_pdf_is_rejected():
    with pytest.raises(rag.PDFError, match="scanné"):
        rag.load_pdf(make_pdf([[], []]))


def test_invalid_file_is_rejected():
    with pytest.raises(rag.PDFError):
        rag.load_pdf(b"ceci n'est pas un pdf")
