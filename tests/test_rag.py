"""Model indirmeden ve API çağırmadan çalışan testler."""

import hashlib
import math
import re
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from rag.assistant import Answer, Assistant, MissingCredentials, Turn
from rag.chunking import split_text
from rag.index import DocumentIndex
from rag.loaders import UnreadableFile, load_file


class WordEmbedder:
    """Gerçek model yerine geçer: ortak kelimesi çok olan metinler yakın çıkar."""

    name = "test"

    def embed_query(self, text):
        vector = [0.001] * 256
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        length = math.sqrt(sum(x * x for x in vector))
        return [x / length for x in vector]

    def embed_passages(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "belgeler"
    folder.mkdir()
    (folder / "izin.txt").write_text("Yıllık izin 16 iş günüdür.", encoding="utf-8")
    (folder / "yemek.txt").write_text("Yemek harcırahı 650 liradır.", encoding="utf-8")
    return folder


@pytest.fixture
def index(docs, tmp_path):
    return DocumentIndex(WordEmbedder(), docs, tmp_path / "indeks")


# --- Parçalama ---

def test_chunks_respect_size_and_lose_no_word():
    words = [f"kelime{i}." for i in range(500)]
    chunks = split_text(" ".join(words), 200, 40)
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert set(words) == {word for chunk in chunks for word in chunk.split()}


def test_neighbouring_chunks_overlap():
    first, second, *_ = split_text(" ".join(f"k{i}" for i in range(200)), 100, 30)
    assert set(first.split()) & set(second.split())


def test_text_without_spaces_terminates():
    assert "".join(split_text("x" * 950, 100, 0)) == "x" * 950


# --- Okuma ---

@pytest.mark.parametrize("encoding", ["utf-8", "cp1254"])
@pytest.mark.parametrize("separator", [",", ";"])
def test_csv_rows_carry_column_names(tmp_path, encoding, separator):
    path = tmp_path / "a.csv"
    path.write_bytes(f"Şehir{separator}Kod\nIğdır{separator}007\n".encode(encoding))
    assert load_file(path)[0].text == "Şehir: Iğdır; Kod: 007"


def test_excel_sheets_become_sections(tmp_path):
    path = tmp_path / "a.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"Ürün": ["Çay"]}).to_excel(writer, sheet_name="Liste", index=False)
        pd.DataFrame({"Ürün": ["Kahve"]}).to_excel(writer, sheet_name="Eski", index=False)
    assert [(s.text, s.location) for s in load_file(path)] == [
        ("Ürün: Çay", "sayfa: Liste"),
        ("Ürün: Kahve", "sayfa: Eski"),
    ]


def test_broken_pdf_is_reported(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"pdf degil")
    with pytest.raises(UnreadableFile):
        load_file(path)


# --- İndeks ---

def test_sync_only_processes_changes(index, docs):
    assert index.sync().added == ["izin.txt", "yemek.txt"]
    assert index.sync().unchanged == ["izin.txt", "yemek.txt"]

    (docs / "izin.txt").write_text("Yıllık izin 20 iş günüdür.", encoding="utf-8")
    (docs / "yemek.txt").unlink()
    (docs / "bos.txt").write_text(" ")
    report = index.sync()
    assert (report.added, report.removed, list(report.problems)) == (["izin.txt"], ["yemek.txt"], ["bos.txt"])
    assert [p.text for p in index.search("izin")] == ["Yıllık izin 20 iş günüdür."]


def test_half_indexed_file_is_processed_again(index, docs):
    (docs / "uzun.txt").write_text("cümle. " * 1000, encoding="utf-8")
    index.sync()
    index._collection.delete(ids=["uzun.txt#0"])
    assert index.sync().added == ["uzun.txt"]


def test_search_ranks_relevant_passage_first(index):
    index.sync()
    assert index.search("yemek harcırahı ne kadar")[0].file == "yemek.txt"


# --- Cevaplama ---

class FakeClient:
    api_key = "test"

    def __init__(self, events, stop_reason="end_turn"):
        self.beta = NS(messages=self)
        self._events, self._stop_reason = events, stop_reason

    def stream(self, **request):
        self.request = request
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def __iter__(self):
        return iter(self._events)

    def get_final_message(self):
        return NS(stop_reason=self._stop_reason)


def text(value):
    return NS(type="content_block_delta", delta=NS(type="text_delta", text=value))


def cite(position):
    return NS(type="content_block_delta", delta=NS(type="citations_delta", citation=NS(search_result_index=position)))


STOP = NS(type="content_block_stop")


def ask(index, client, question="yıllık izin", history=()):
    answer = Answer()
    pieces = list(Assistant(index, client).stream(question, list(history), answer))
    assert "".join(pieces) == answer.text
    return answer


def test_citations_become_numbered_sources(index):
    index.sync()
    client = FakeClient([text("A"), cite(1), cite(1), STOP, text(" B"), cite(0), cite(1), STOP, text(" C"), STOP])
    answer = ask(index, client)
    sent = client.request["messages"][-1]["content"]
    assert answer.text == "A [1] B [2][1] C"
    assert [s.label for s in answer.sources] == [sent[1]["title"], sent[0]["title"]]


def test_history_is_sent_and_used_in_search(index):
    index.sync()
    client = FakeClient([text("A"), STOP])
    ask(index, client, "peki ya sonra", [Turn("yemek harcırahı", "650 lira [1]")])
    messages = client.request["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    results = [b["title"] for b in messages[-1]["content"] if b["type"] == "search_result"]
    assert "yemek.txt" in results and len(results) == len(set(results))


@pytest.mark.parametrize("reason, expected", [("refusal", "güvenlik"), ("max_tokens", "kesildi")])
def test_incomplete_answers_are_flagged(index, reason, expected):
    index.sync()
    assert expected in ask(index, FakeClient([text("A"), STOP], reason)).text


def test_empty_index_does_not_call_claude(index):
    client = FakeClient([])
    assert "belge yok" in ask(index, client).text
    assert not hasattr(client, "request")


def test_missing_credentials_are_explained(index):
    index.sync()
    client = FakeClient([])
    client.api_key = None
    with pytest.raises(MissingCredentials):
        ask(index, client)
