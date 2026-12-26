import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from remem.offline import ConceptHashEmbedder, count_tokens
from remem.types import Candidate, ScoredCandidate


class FakeChat:
    """Minimal OpenAI-compatible chat stub for unit tests."""

    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


@pytest.fixture(scope="session")
def embedder():
    return ConceptHashEmbedder(256)


@pytest.fixture
def mcp_server(tmp_path, monkeypatch):
    import remem.mcp_server as srv
    monkeypatch.setenv("REMEM_PATH", str(tmp_path / "store"))
    monkeypatch.setattr(srv, "_mem", None)
    monkeypatch.setattr(srv, "_unreported", {})
    yield srv
    if srv._mem is not None:
        srv._mem.close()
        srv._mem = None


def mk_cand(fid, text="x y z", sim=0.5, rank=0, tokens=None, time=1.7e9):
    return Candidate(fact_id=fid, text=text, tokens=tokens or count_tokens(text), time=time, sim=sim, base_rank=rank)


def mk_scored(fid, prob, tokens=10, sim=0.5, text="x", rank=0):
    c = mk_cand(fid, text, sim, rank, tokens)
    return ScoredCandidate(cand=c, utility=prob, prob=prob, components={}, state="ACTIVE", text=text, tokens=tokens)
