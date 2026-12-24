from app.core.config import Settings
from app.services.prompts import NO_ANSWER, build_messages
from app.services.rag import answer_question
from app.services.vector_store import VectorStore
from tests.test_vector_search import FakeEmbedder, make_chunks


class FakeLLM:
    def __init__(self, pieces):
        self.pieces = pieces
        self.calls = []

    def stream(self, messages):
        self.calls.append(messages)
        yield from self.pieces


def build(tmp_path, pieces=("Two years ", "[1].")):
    fake = FakeEmbedder()
    vectors = VectorStore(tmp_path, "fake")
    chunks = make_chunks()
    vectors.replace_document(
        "d1", chunks, fake.embed_documents([c.embedding_text() for c in chunks])
    )
    return Settings(rag_min_score=0.2), fake, vectors, FakeLLM(list(pieces))


def test_relevant_question_gets_cited_answer(tmp_path):
    settings, fake, vectors, llm = build(tmp_path)
    result = answer_question(
        "how long does the warranty last", settings, fake, vectors, llm
    )
    assert result.found
    assert result.sources[0].section == "FAQ > Warranty"
    assert result.sources[0].cited
    assert result.answer == "Two years [1]."
    prompt = llm.calls[0][1]["content"]
    assert (
        "The warranty lasts two years." in prompt
        and "how long does the warranty last" in prompt
    )


def test_irrelevant_question_skips_the_llm(tmp_path):
    settings, fake, vectors, llm = build(tmp_path)
    result = answer_question("chocolate cake recipe", settings, fake, vectors, llm)
    assert not result.found
    assert result.answer == NO_ANSWER
    assert llm.calls == []  # we never bothered the slow model


def test_invented_citation_numbers_are_ignored(tmp_path):
    settings, fake, vectors, llm = build(tmp_path, pieces=("Probably so [7].",))
    result = answer_question(
        "how long does the warranty last", settings, fake, vectors, llm
    )
    assert not any(s.cited for s in result.sources)


def test_prompt_contains_rules_and_numbered_sources(tmp_path):
    settings, fake, vectors, _ = build(tmp_path)
    from app.services.retrieval import retrieve

    sources = retrieve("how long does the warranty last", settings, fake, vectors)
    system, user = build_messages("question?", sources)
    assert NO_ANSWER in system["content"]
    assert "[1] (faq.md, FAQ > Warranty)" in user["content"]
