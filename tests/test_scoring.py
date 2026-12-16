"""The scoring request is retried after a network timeout (no real server used)."""

import httpx

from trustfill import scoring


class FakeServer:
    def __init__(self) -> None:
        self.httpx_kwargs: dict = {}


def test_score_official_retries_after_timeout(monkeypatch) -> None:
    server = FakeServer()
    calls = []

    def fake_check(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.WriteTimeout("upload too slow")
        return {"overall": {"crps": 0.1}}

    monkeypatch.setattr(scoring.ch, "_server", lambda: server)
    monkeypatch.setattr(scoring.ch, "check", fake_check)
    monkeypatch.setattr(scoring.time, "sleep", lambda seconds: None)

    result = scoring.score_official({}, "afm_height", maps_per_group=0)

    assert result == {"overall": {"crps": 0.1}}
    assert len(calls) == 2
    assert server.httpx_kwargs["timeout"] == scoring.NETWORK_TIMEOUT_S
