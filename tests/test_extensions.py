"""Fact extraction, tokenizer switch, LangChain retriever and the HTML dashboard."""

import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from remem import ReMem
from remem.extract import LLMFactExtractor, SentenceSplitter, parse_facts


class FakeChat:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def test_llm_extractor_parses_and_normalises_and_feeds_supersession(embedder):
    reply = "Here you go:\n" + json.dumps({"facts": [
        {"text": "The billing service exposes API version v1.", "entity": "Billing", "attribute": "API Version", "role": "state"},
        {"text": "The billing service now exposes API version v2.", "entity": "billing", "attribute": "api_version", "role": "STATE"},
        {"text": "", "entity": "x"},                                  # skipped
        {"text": "Team lunch is on Thursday.", "role": "weird"},      # unknown role -> note
    ]})
    client = FakeChat(reply)
    facts = LLMFactExtractor(client, "m").extract("User: we moved billing to v2.")
    assert [f.attribute for f in facts] == ["api_version", "api_version", None]
    assert facts[0].entity == "billing" and facts[1].role == "state" and facts[2].role == "note"
    assert "User: we moved billing to v2." in client.calls[0]["messages"][0]["content"]
    # extracted facts only replace older ones when the update checker confirms it
    kept = ReMem(None, embedder=embedder)
    ids = kept.add_conversation("ignored", extractor=SimpleNamespace(extract=lambda t: facts))
    assert len(ids) == 3 and kept.inspect(ids[0])["state"] == "ACTIVE"
    m = ReMem(None, embedder=embedder, update_checker=lambda old, new: True)
    ids = m.add_conversation("User: we moved billing to v2.", extractor=SimpleNamespace(extract=lambda t: facts))
    assert m.inspect(ids[0])["state"] == "INVALIDATED"
    hit = m.search("Which API version does billing expose?").items[0]
    assert hit.source == "User: we moved billing to v2." and hit.time is not None


def test_parse_facts_never_raises_on_garbage():
    assert parse_facts("no json here") == [] and parse_facts('{"facts": "nope"}') == [] and parse_facts("{bad json}") == []


def test_parse_facts_normalizes_blank_and_punctuation_keys():
    reply = json.dumps({"facts": [
        {"text": "Billing uses v2.", "entity": "   ", "attribute": "!!!", "role": "state"},
        {"text": "Payments uses eu-west-1.", "entity": " Payments ", "attribute": "---", "role": "state"},
    ]})
    facts = parse_facts(reply)
    assert len(facts) == 2
    assert facts[0].entity is None and facts[0].attribute is None
    assert facts[1].entity == "payments" and facts[1].attribute is None


def test_sentence_splitter_fallback(embedder):
    facts = SentenceSplitter().extract("User: Hi! The payments service runs in eu-west-1. What about billing?\nAssistant: Billing runs in us-east-1 now.")
    assert [f.text for f in facts] == ["The payments service runs in eu-west-1.", "Billing runs in us-east-1 now."]
    assert ReMem(None, embedder=embedder).add_conversation("The payments service runs in eu-west-1.")


def test_tokenizer_switch(monkeypatch):
    from remem.offline import count_tokens, set_tokenizer

    requested = []

    def get_encoding(name):
        requested.append(name)
        return SimpleNamespace(encode=lambda _text: [1, 2, 3])

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=get_encoding))
    text = "The payments service is hosted in eu-west-1."
    proxy = count_tokens(text)
    try:
        set_tokenizer("tiktoken")
        assert count_tokens(text) == 3
        set_tokenizer("tiktoken:o200k_base")
        assert requested == ["cl100k_base", "o200k_base"]
    finally:
        set_tokenizer(None)
    assert count_tokens(text) == proxy
    with pytest.raises(ValueError):
        set_tokenizer("nonsense")


@pytest.mark.skipif(importlib.util.find_spec("langchain_core") is None, reason="langchain-core not installed")
def test_langchain_retriever_round_trip(embedder):
    from remem.integrations.langchain import ReMemRetriever
    r = ReMemRetriever(memory=ReMem(None, embedder=embedder), k=3, task="api")
    r.add_texts(["The billing service exposes API version v2.", "Team lunch moved to Thursday."])
    docs = r.invoke("Which API version does billing expose?")
    assert docs and "v2" in docs[0].page_content and docs[0].metadata["search_id"]
    credit = r.feedback(True, used_ids=[docs[0].metadata["id"]])
    assert credit[docs[0].metadata["id"]] >= 0.5
    with pytest.raises(ValueError):
        r.feedback(True)                                              # the search was already reported


def test_dashboard_html_is_self_contained_and_escapes(embedder, tmp_path):
    from remem.viz.dashboard import build_html, main
    store = tmp_path / "R&D"
    m = ReMem(store, embedder=embedder)
    m.add("Payload </script><b>not markup</b> stays text.", fact_id='Custom"Id&1')
    m.add("The billing service exposes API version v2.")
    page = build_html(m.system.ledger, "test")
    assert "</script><b>" not in page and r"<\/script>" in page        # cannot break out of the script tag
    assert 'data-id="${esc(r.id)}"' in page and 'data-id="${r.id}"' not in page
    assert "r.id.toLowerCase().includes(q)" in page
    assert "http" not in page.split("<script>")[0].lower().replace("http-equiv", "")   # no external assets
    out = tmp_path / "d.html"
    assert main([str(store), "-o", str(out)]) == 0 and out.stat().st_size > 1000
    rendered = out.read_text(encoding="utf-8")
    assert "R&D" in rendered and "R&amp;D" not in rendered
