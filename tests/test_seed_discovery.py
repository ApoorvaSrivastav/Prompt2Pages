import json

from prompt2pages import seed_discovery

ATOM = b'''<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>https://arxiv.org/abs/2401.01234v2</id><title> A Test Paper </title>
<summary>Abstract only.</summary><published>2024-01-01T00:00:00Z</published></entry></feed>'''

def test_arxiv_atom_parsing_and_search_are_abstract_only(monkeypatch):
    seen = {}
    def fake_request(url, **kwargs):
        seen["url"] = url
        return ATOM
    monkeypatch.setattr(seed_discovery, "request", fake_request)
    records = seed_discovery.arxiv_search('all:"prompt injection"', 10, 5)
    assert records == [{"key": "2401.01234", "title": "A Test Paper",
                        "url": "https://arxiv.org/abs/2401.01234", "body": "Abstract only.",
                        "published": "2024-01-01T00:00:00Z"}]
    assert "start=10" in seen["url"] and "max_results=5" in seen["url"]
    assert "/pdf/" not in seen["url"]


def test_lesswrong_posts_query_resolves_post_fields_and_matches_topic(monkeypatch):
    captured = {}
    def fake_request(url, **kwargs):
        captured["url"] = url
        captured["payload"] = json.loads(kwargs["data"])
        return json.dumps({"data": {"posts": {"results": [
            {"_id": "abc123", "title": "Prompt injection in agents", "slug": "prompt-injection",
             "postedAt": "2026-01-01", "pageUrl": "https://www.lesswrong.com/posts/abc123/prompt-injection",
             "contents": {"html": "<p>Security analysis</p>"}},
            {"_id": "xyz", "title": "Unrelated post", "pageUrl": "https://www.lesswrong.com/posts/xyz/unrelated",
             "contents": {"html": "Nothing here"}},
        ]}}}).encode()
    monkeypatch.setattr(seed_discovery, "request", fake_request)
    records = seed_discovery.lesswrong_search("prompt injection", 20, 10)
    assert len(records) == 1
    assert records[0]["key"] == "abc123"
    assert records[0]["url"] == "https://www.lesswrong.com/posts/abc123/prompt-injection"
    assert records[0]["title"] == "Prompt injection in agents"
    assert records[0]["body"] == "<p>Security analysis</p>"
    assert "search" not in captured["payload"]["query"]
    assert captured["payload"]["variables"] == {"limit": 10, "offset": 20}


def test_lesswrong_graphql_errors_are_reported(monkeypatch):
    monkeypatch.setattr(seed_discovery, "request", lambda *a, **k: b'{"errors":[{"message":"bad query"}]}')
    try:
        seed_discovery.lesswrong_search("injection", 0, 5)
    except RuntimeError as exc:
        assert "bad query" in str(exc)
    else:
        raise AssertionError("GraphQL errors must not be silently ignored")
