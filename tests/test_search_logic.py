"""Tests for the parts of search and evaluation that need no running service."""

from __future__ import annotations

from pathlib import Path

import pytest

from codesearch.evaluation import (
    Question,
    Target,
    evaluate,
    first_hit_rank,
    is_hit,
    load_questions,
    profile,
    render_profile,
)
from codesearch.indexer import module_name, searchable_text
from codesearch.languages import is_test_path
from codesearch.lexical import document_vector, query_vector, tokenize
from codesearch.models import (
    DeviceUnavailableError,
    _out_of_memory,
    batch_size_for,
    resolve_device,
    shrinking,
)
from codesearch.search import Hit, about_tests, classify, code_names, fuse
from codesearch.timing import Stages


def hit(
    chunk_id: str, path: str = "a.py", lines: tuple[int, int] = (1, 9), symbol: str | None = None
) -> Hit:
    return Hit(chunk_id, path, lines[0], lines[1], "definition", symbol, 1.0)


def test_identifiers_are_indexed_whole_and_by_their_parts() -> None:
    assert tokenize("AsyncClient") == ["asyncclient", "async", "client"]
    assert tokenize("get_user_by_id") == ["get_user_by_id", "get", "user", "by", "id"]
    assert tokenize("HTTPStatusError") == ["httpstatuserror", "http", "status", "error"]
    assert tokenize("_private x = 1") == ["private"]


def test_version_numbers_are_tokens_only_when_asked_for() -> None:
    text = "Drop support for Python 3.7 and httpcore 0.18.0, see RFC 2069, timeout=5.0."

    assert "3.7" not in tokenize(text)
    with_versions = tokenize(text, versions=True)
    assert [token for token in with_versions if "." in token] == ["3.7", "0.18.0", "5.0"]
    assert {"drop", "python", "httpcore", "rfc", "2069"} <= set(with_versions)
    # A leading v is dropped; a branch name like 1.2.x and a file name are not versions.
    odd = tokenize("release-1.2.x, v2.0, 10.0.0.1/8 and file.py", versions=True)
    assert [token for token in odd if "." in token] == ["2.0", "10.0.0.1"]
    assert set(query_vector("Python 3.7", versions=True)[0]) > set(query_vector("Python 3.7")[0])


def test_a_query_shares_dimensions_with_documents_that_contain_its_words() -> None:
    document, _ = document_vector(tokenize("def send_request(client): ..."), average_length=5)
    query, weights = query_vector("send request")

    assert set(query) <= set(document)
    assert weights == [1.0, 1.0]
    assert query_vector("!!") == ([], [])


def test_repeating_a_term_helps_less_each_time_and_long_documents_are_penalized() -> None:
    def weight(count: int, padding: int) -> float:
        tokens = ["alpha"] * count + [f"filler{n}" for n in range(padding)]
        indices, values = document_vector(tokens, average_length=10)
        return dict(zip(indices, values, strict=True))[query_vector("alpha")[0][0]]

    assert weight(1, 9) < weight(2, 8) < weight(4, 6)
    assert weight(2, 8) - weight(1, 9) > weight(4, 6) - weight(3, 7)
    assert weight(1, 9) > weight(1, 99)


@pytest.mark.parametrize(
    ("query", "kind"),
    [
        ("AsyncClient", "name"),
        ("httpx.get", "name"),
        ("_send_single_request", "name"),
        ("How does DigestAuth build the header?", "mixed"),
        ("what does raise_for_status do", "mixed"),
        ("how does the Client pick a transport", "mixed"),
        ("follow redirects automatically", "text"),
        ("How do I use HTTP proxies", "text"),
    ],
)
def test_queries_are_classified_by_whether_they_name_code(query: str, kind: str) -> None:
    assert classify(query) == kind


def test_code_names_are_picked_out_of_a_sentence() -> None:
    assert code_names("How does DigestAuth call _build_auth_header on the Response?") == [
        "DigestAuth",
        "_build_auth_header",
        "Response",
    ]
    assert code_names("Timeouts in `connect` and HTTP calls") == ["connect"]


def test_fusion_rewards_agreement_between_lists() -> None:
    fused = fuse([[hit("a"), hit("b"), hit("c")], [hit("c"), hit("b")], [hit("b")]])

    # b is never first, but it is near the top of all three lists.
    assert [result.chunk_id for result in fused] == ["b", "c", "a"]
    assert fused[0].score > fused[1].score > fused[2].score


def test_a_hit_must_be_the_right_definition_not_just_the_right_file() -> None:
    target = Target("pkg/a.py", 10, 20, "Klass.method")

    assert is_hit(hit("1", "pkg/a.py", (10, 20), "Klass.method"), target)
    assert is_hit(hit("2", "pkg/a.py", (14, 20), "Klass.method"), target)  # a part of it
    assert is_hit(hit("3", "pkg/a.py", (5, 40), "Klass"), target)  # a chunk holding all of it
    assert not is_hit(hit("4", "pkg/a.py", (21, 30), "Klass.other"), target)
    assert not is_hit(hit("5", "pkg/b.py", (10, 20), "Klass.method"), target)
    assert is_hit(hit("6", "docs/x.md", (1, 30)), Target("docs/x.md", 12, 12))
    assert not is_hit(hit("7", "docs/x.md", (13, 30)), Target("docs/x.md", 12, 12))
    # A long section is split into several chunks; each of them is that section.
    section = Target("docs/x.md", 12, 12, "Guide > Install")
    assert is_hit(hit("8", "docs/x.md", (40, 60), "Guide > Install"), section)
    assert not is_hit(hit("9", "docs/x.md", (61, 80), "Guide > Usage"), section)


def test_metrics_are_computed_from_the_rank_of_the_first_hit(tmp_path: Path) -> None:
    benchmark = tmp_path / "bench.toml"
    benchmark.write_text(
        "question = [\n"
        '  { id = "q1", category = "x", text = "one", expect = ["a.py::f"] },\n'
        '  { id = "q2", category = "x", text = "two", expect = ["a.py::g"] },\n'
        '  { id = "q3", category = "y", text = "three", expect = ["a.py::h"] },\n'
        "]\n"
    )
    questions = load_questions(benchmark)
    targets = {
        "q1": [Target("a.py", 1, 2, "f")],
        "q2": [Target("a.py", 3, 4, "g")],
        "q3": [Target("a.py", 5, 6, "h")],
    }
    answers = {
        "one": [hit("1", symbol="f")],  # rank 1
        "two": [hit("9", lines=(50, 60), symbol="zzz"), hit("2", symbol="g")],  # rank 2
        "three": [hit("9", lines=(50, 60), symbol="zzz")],  # never
    }
    result = evaluate(questions, targets, {"fake": lambda text: answers[text]})["fake"]

    assert first_hit_rank(answers["two"], targets["q2"]) == 2
    assert result.recall[1] == pytest.approx(1 / 3)
    assert result.recall[5] == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx((1 + 1 / 2) / 3)
    assert result.recall_by_category == {"x": 1.0, "y": 0.0}


def test_module_names_and_searchable_text() -> None:
    assert module_name("httpx/_client.py") == "httpx._client"
    assert module_name("httpx/__init__.py") == "httpx"
    assert searchable_text("a/b.py", "K.m", "return 1\n", "def m(self)") == (
        "path: a/b.py\nsymbol: K.m\ndef m(self)\nreturn 1\n"
    )


def test_answers_are_scored_by_what_they_cite() -> None:
    from codesearch.answering import Answer, number_sources
    from codesearch.evaluation import Question, evaluate_answers, render_answer_report

    questions = [
        Question("q1", "x", "one", ("a.py::f",)),
        Question("q2", "x", "two", ("a.py::g",)),
        Question("q3", "x", "three", ("a.py::h",)),
    ]
    targets = {
        "q1": [Target("a.py", 1, 2, "f")],
        "q2": [Target("a.py", 3, 4, "g")],
        "q3": [Target("a.py", 5, 6, "h")],
    }
    right = {"one": "f", "two": "g", "three": "zzz"}  # retrieval misses the third

    def retrieve(text: str):  # type: ignore[no-untyped-def]
        hits = [
            hit("1", lines=(50, 60), symbol=right[text]),
            hit("2", lines=(70, 80), symbol="other"),
        ]
        return number_sources(hits, ["code", "code"])

    def answer(text: str, sources):  # type: ignore[no-untyped-def]
        if text == "one":  # cites the correct source
            return Answer("ok [1]", True, (sources[0],), (), "m", 100, 10)
        if text == "two":  # answers, but from the wrong source
            return Answer("ok [2]", True, (sources[1],), (9,), "m", 100, 10)
        return Answer("not enough", False, (), (), "m", 100, 10)

    records = evaluate_answers(questions, targets, retrieve, answer)
    # A question the model could not be asked at all leaves no record: it is
    # asked again by the next run instead of counting as a wrong answer.
    assert evaluate_answers(questions, targets, retrieve, lambda question, sources: None) == []

    assert [r.retrieved for r in records] == [True, True, False]
    assert [r.answered for r in records] == [True, True, False]
    assert [r.cited_correctly for r in records] == [True, False, False]
    report = render_answer_report("t", records, input_price=4.0, output_price=20.0)
    assert "| Citation accuracy: answers that cite a correct source | 50.0% (1/2) |" in report
    assert "| When no correct source was retrieved: declined to answer | 100.0% (1/1) |" in report
    assert "| Citations that matched no source | 1 |" in report
    assert "| Cost | $0.00 |" in report


def test_batches_shrink_as_texts_get_longer_so_memory_stays_bounded() -> None:
    assert batch_size_for(longest_characters=300, limit=8) == 8
    assert batch_size_for(longest_characters=1150, limit=8) == 8  # 384 tokens: still a full batch
    assert batch_size_for(longest_characters=1500, limit=8) == 4
    assert batch_size_for(longest_characters=3000, limit=8) == 1
    assert (
        batch_size_for(longest_characters=10**6, limit=8) == 1
    )  # texts are cut at the model's limit
    assert batch_size_for(longest_characters=0, limit=8) == 8


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_auth.py",
        "tests/client/helpers.py",
        "Tests/Helpers.py",
        "package/testing/factories.py",
        "package/test_models.py",
        "package/models_test.py",
        "package/tests.py",
        "conftest.py",
        "package/conftest.py",
    ],
)
def test_test_files_are_recognised_by_where_they_are_and_what_they_are_called(path: str) -> None:
    assert is_test_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "httpx/_client.py",
        "httpx/_transports/mock.py",
        "docs/testing.md",
        "latest/client.py",
        "contest/app.py",
        "package/attestation.py",
        "package/protest_utils.py",
    ],
)
def test_code_that_merely_sounds_like_a_test_is_not_one(path: str) -> None:
    assert not is_test_path(path)


@pytest.mark.parametrize(
    "question",
    [
        "which test covers digest authentication",
        "how is the retry logic tested",
        "what do the pytest fixtures for the client set up",
        "what does test_digest_auth check",
        "how does `TestClient` differ from Client",
        "where is conftest used",
    ],
)
def test_a_question_is_about_tests_when_it_says_so_or_names_one(question: str) -> None:
    assert about_tests(question)


@pytest.mark.parametrize(
    "question",
    [
        "how are redirects followed",
        "where is the latest response stored",
        "how does AsyncClient.send pick a transport",
        "what makes a request fastest",
        "how is the attestation header built",
    ],
)
def test_a_question_about_the_code_is_not_about_tests(question: str) -> None:
    assert not about_tests(question)


@pytest.mark.parametrize(
    "question",
    [
        "how does pytest find conftest files",
        "how does pytest discover test files",
        "how are test modules imported",
        "how is a test collected",
        "what happens when a test fails",
        "how are fixtures ordered by their scope",
        "how are temporary directories for tests created",
        "which tests does --last-failed run",
    ],
)
def test_in_a_project_about_testing_the_word_test_is_just_its_subject(question: str) -> None:
    assert about_tests(question)  # anywhere else it means the tests of the project
    assert not about_tests(question, testing_project=True)


@pytest.mark.parametrize(
    "question",
    [
        "which test checks the scope of a fixture",
        "what tests cover approx",
        "is there a test for capsys",
        "where are the tests for monkeypatch",
        "how is the junit report tested",
        "show me the unit tests of the cache",
        "what is in the test suite of the logging plugin",
        "where are the test files for monkeypatch",
        "what does testing/test_capture.py check",
        "what does test_capture_is_represented check",
    ],
)
def test_even_there_a_question_can_ask_for_the_tests(question: str) -> None:
    assert about_tests(question, testing_project=True)


def test_a_name_that_only_looks_like_a_test_is_code_if_it_is_defined_in_the_code() -> None:
    question = "how does TestClient send a request"

    assert about_tests(question)
    assert not about_tests(question, is_code=lambda name: name == "TestClient")


def test_the_models_run_on_a_gpu_only_when_one_can_be_used() -> None:
    assert resolve_device("auto", lambda: True) == "cuda"
    assert resolve_device("auto", lambda: False) == "cpu"
    assert resolve_device("cuda", lambda: True) == "cuda"


def test_asking_for_the_cpu_does_not_even_look_for_a_gpu() -> None:
    def look() -> bool:
        raise AssertionError("looked for a GPU")

    assert resolve_device("cpu", look) == "cpu"


def test_asking_for_a_gpu_that_is_not_there_fails_instead_of_using_the_cpu() -> None:
    # On a rented GPU a quiet fall back would run for hours at CPU speed.
    with pytest.raises(DeviceUnavailableError, match="cannot use a GPU"):
        resolve_device("cuda", lambda: False)


class OutOfMemoryError(Exception):
    """Stands in for torch.OutOfMemoryError."""


def test_a_batch_that_does_not_fit_on_the_gpu_is_halved_until_it_does() -> None:
    tried: list[int] = []
    freed: list[None] = []

    def run(size: int) -> str:
        tried.append(size)
        if size > 16:  # what a small card holds
            raise OutOfMemoryError
        return f"done {size} at a time"

    def oom(error: BaseException) -> bool:
        return isinstance(error, OutOfMemoryError)

    result = shrinking(run, 64, out_of_memory=oom, free=lambda: freed.append(None))

    assert result == "done 16 at a time"
    assert tried == [64, 32, 16]
    assert len(freed) == 2  # what the failed tries held is given back each time


def test_only_running_out_of_memory_is_tried_again() -> None:
    def oom(error: BaseException) -> bool:
        return isinstance(error, OutOfMemoryError)

    def broken(size: int) -> None:
        raise ValueError("a real failure")

    with pytest.raises(ValueError, match="a real failure"):
        shrinking(broken, 64, out_of_memory=oom, free=lambda: None)

    tried: list[int] = []

    def never_fits(size: int) -> None:
        tried.append(size)
        raise OutOfMemoryError

    with pytest.raises(OutOfMemoryError):  # not even one text fits: that is the failure
        shrinking(never_fits, 4, out_of_memory=oom, free=lambda: None)
    assert tried == [4, 2, 1]


def test_the_real_out_of_memory_error_is_recognised() -> None:
    import torch

    assert _out_of_memory(torch.OutOfMemoryError("CUDA out of memory"))
    assert not _out_of_memory(RuntimeError("something else"))


def test_a_profile_reports_each_stage_with_its_share_of_the_time() -> None:
    questions = [Question("q1", "c", "one", ("x",)), Question("q2", "c", "two", ("x",))]

    def search(text: str, stages: Stages) -> None:
        with stages.measure("keyword search"):
            pass
        if text == "two":  # like a reranker that only some questions reach
            with stages.measure("rerank"):
                pass

    samples = profile(questions, search)

    assert list(samples) == ["keyword search", "rerank"]
    assert [len(values) for values in samples.values()] == [2, 1]
    report = render_profile("Title", 2, {"keyword search": [1.0, 3.0], "rerank": [36.0]})
    assert "| keyword search | 2 | 2.0 | 2.0 | 3.0 | 10.0% |" in report
    assert "| rerank | 1 | 36.0 | 36.0 | 36.0 | 90.0% |" in report
    assert "Mean time per question: 20 ms." in report
    assert "Mean time per question: 0 ms." in render_profile("Empty", 0, {})
