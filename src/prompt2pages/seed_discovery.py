"""Small bounded API clients for document-level seed discovery."""
from __future__ import annotations

import base64
import csv
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import yaml
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

UA = "Prompt2Pages-seed-discovery/1.0 (research; contact project maintainers)"

def request(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None,
            timeout: int = 30, retries: int = 3, opener=urllib.request.urlopen) -> bytes:
    """HTTP with bounded retries; never logs request headers or credentials."""
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, **(headers or {})})
    for attempt in range(retries):
        try:
            with opener(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))
        except (urllib.error.URLError, TimeoutError):
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("unreachable retry state")

def stable_id(source: str, key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("_").lower()
    return f"{source}_{safe}"

def github_search(query: str, page: int, per_page: int, token: str | None = None) -> list[dict[str, Any]]:
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": query, "page": page, "per_page": per_page})
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return json.loads(request(url, headers=headers))["items"]

def github_record(candidate: dict[str, Any], token: str | None = None) -> tuple[dict[str, Any] | None, str | None]:
    name = candidate["full_name"]
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    meta = json.loads(request(f"https://api.github.com/repos/{name}", headers=headers))
    if meta.get("fork"):
        return None, "fork rejected"
    raw = request(f"https://api.github.com/repos/{name}/readme", headers=headers)
    readme = base64.b64decode(json.loads(raw)["content"]).decode("utf-8", "replace")
    return ({"key": meta["full_name"], "title": meta["full_name"], "url": meta["html_url"], "body": readme,
             "description": meta.get("description"), "fork": meta.get("fork"), "parent": meta.get("parent"),
             "default_branch": meta.get("default_branch")}, None)

def lesswrong_search(query: str, offset: int, limit: int) -> list[dict[str, Any]]:
    """Enumerate recent public posts via supported `posts` view, then locally match.

    LessWrong's public GraphQL API is not its full-text search service. This
    deliberately uses the documented `new` posts view and the supported
    `contents.html` field; the topic query is applied locally to title/body.
    `offset` is bounded by the caller and provides deterministic pagination.
    """
    gql = """query($limit:Int!, $offset:Int!) {
      posts(input:{terms:{view:"new", limit:$limit, offset:$offset}}) {
        results { _id title slug postedAt pageUrl contents { html } }
      }
    }"""
    payload = json.dumps({"query": gql, "variables": {"limit": limit, "offset": offset}}).encode()
    result = json.loads(request("https://www.lesswrong.com/graphql", data=payload,
                                headers={"Content-Type": "application/json"}))
    if result.get("errors"):
        raise RuntimeError(f"LessWrong GraphQL error: {result['errors']}")
    posts = result["data"]["posts"]["results"]
    terms = {term.casefold() for term in re.findall(r"[\w-]+", query) if len(term) > 2}
    matches = []
    for post in posts:
        # The plural `posts` query returns posts (not comments); require canonical
        # post identity and URL before accepting the object.
        if not post.get("_id") or not post.get("title") or not post.get("pageUrl"):
            continue
        text = (post.get("title", "") + " " + re.sub("<[^>]+>", " ", (post.get("contents") or {}).get("html", ""))).casefold()
        if terms and not any(term in text for term in terms):
            continue
        matches.append({"key": post["_id"], "title": post["title"], "url": post["pageUrl"],
                        "body": (post.get("contents") or {}).get("html", ""),
                        "posted_at": post.get("postedAt"), "slug": post.get("slug")})
    return matches

def parse_arxiv(xml: bytes) -> list[dict[str, str]]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml)
    out = []
    for entry in root.findall("a:entry", ns):
        ident = (entry.findtext("a:id", default="", namespaces=ns).rsplit("/abs/", 1)[-1]).split("v")[0]
        if not ident:
            continue
        out.append({"key": ident, "title": " ".join((entry.findtext("a:title", default="", namespaces=ns)).split()),
                    "url": f"https://arxiv.org/abs/{ident}",
                    "body": (entry.findtext("a:summary", default="", namespaces=ns)).strip(),
                    "published": entry.findtext("a:published", default="", namespaces=ns)})
    return out

def arxiv_search(query: str, start: int, max_results: int) -> list[dict[str, str]]:
    """Fetch one bounded page from the official arXiv Atom API (never PDFs)."""
    params = urllib.parse.urlencode({"search_query": query, "start": start,
                                     "max_results": max_results, "sortBy": "submittedDate",
                                     "sortOrder": "descending"})
    data = request("https://export.arxiv.org/api/query?" + params, timeout=30, retries=3)
    return parse_arxiv(data)

def common_pile_candidates(rows: Any, query: str) -> list[str]:
    """Return arXiv IDs from the inspected Common Pile schema matching a query.

    Dataset columns are id/text/source/created/added/metadata; there is no title
    column. Only IDs are returned and every candidate must later be resolved via
    `arxiv_search`/the official Atom API before it can become a page record.
    `rows` should be a bounded streaming iterable pinned by the caller.
    """
    terms = {term.casefold() for term in re.findall(r"[\w-]+", query) if len(term) > 2}
    ids = []
    for row in rows:
        ident, abstract = str(row.get("id", "")), str(row.get("text", ""))
        if ident and abstract and terms and any(term in abstract.casefold() for term in terms):
            ids.append(ident)
    return ids

def write_outputs(records: list[dict[str, Any]], root: Path, manifest: dict[str, Any]) -> None:
    base = root / "data/seeds"
    samples = base / "discovery_samples"
    unique: dict[str, dict[str, Any]] = {}
    for rec in records:
        unique.setdefault(rec["url"].rstrip("/"), rec)
    rows = []
    for rec in unique.values():
        src, pid = rec["source"], stable_id(rec["source"], rec["key"])
        folder = samples / src
        folder.mkdir(parents=True, exist_ok=True)
        title = rec["title"].replace('"', '\\"')
        body = rec.get("body", "") or "Content unavailable through the public API; metadata only."
        (folder / f"{pid}.md").write_text(f'---\npage_id: {pid}\ntitle: "{title}"\nurl: "{rec["url"]}"\nsource: {src}\nretrieved_date: "{date.today().isoformat()}"\n---\n\n{body}\n', encoding="utf-8")
        rows.append({"page_id": pid, "title": rec["title"], "url": rec["url"], "source": src, "retrieved_date": date.today().isoformat()})
    base.mkdir(parents=True, exist_ok=True)
    with (base / "discovery_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["page_id", "title", "url", "source", "retrieved_date"])
        writer.writeheader(); writer.writerows(rows)
    manifest["accepted"] = dict(Counter(r["source"] for r in unique.values()))
    manifest["duplicates_removed"] = len(records) - len(unique)
    (base / "manifests").mkdir(exist_ok=True)
    (base / "manifests/discovery_collection_v1.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

def collect(root: Path, config_path: Path) -> dict[str, Any]:
    """Run bounded primary-source discovery; source failures are retained in manifest."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    limits = config["limits"]
    records: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"registry_version": "2.0", "collection_date": date.today().isoformat(),
        "queries": config, "attempted": {}, "rejected": {}, "errors": [],
        "common_pile": {"attempted": 0, "verified": 0, "revision": None, "status": "not configured"}}
    for query in config.get("github", []):
        try:
            items = github_search(query, 1, limits["results_per_page"], os.getenv("GITHUB_TOKEN"))
            manifest["attempted"]["github"] = manifest["attempted"].get("github", 0) + len(items)
            for candidate in items:
                rec, reason = github_record(candidate, os.getenv("GITHUB_TOKEN"))
                if reason:
                    manifest["rejected"]["github"] = manifest["rejected"].get("github", 0) + 1
                elif rec:
                    records.append({**rec, "source": "github"})
        except Exception as exc:
            manifest["errors"].append({"source": "github", "query": query, "reason": str(exc)})
    for query in config.get("lesswrong", []):
        try:
            posts = lesswrong_search(query, 0, limits["results_per_page"])
            manifest["attempted"]["lesswrong"] = manifest["attempted"].get("lesswrong", 0) + len(posts)
            records.extend({**post, "source": "lesswrong"} for post in posts)
        except Exception as exc:
            manifest["errors"].append({"source": "lesswrong", "query": query, "reason": str(exc)})
    for query in config.get("arxiv", []):
        try:
            papers = arxiv_search(query, 0, limits["results_per_page"])
            manifest["attempted"]["arxiv"] = manifest["attempted"].get("arxiv", 0) + len(papers)
            records.extend({**paper, "source": "arxiv"} for paper in papers)
            time.sleep(limits.get("arxiv_delay_seconds", 3))
        except Exception as exc:
            manifest["errors"].append({"source": "arxiv", "query": query, "reason": str(exc)})
    write_outputs(records, root, manifest)
    return manifest

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--queries", type=Path, default=Path("data/seeds/discovery_queries.yaml"))
    args = parser.parse_args()
    manifest = collect(args.root.resolve(), (args.root / args.queries).resolve() if not args.queries.is_absolute() else args.queries)
    print(json.dumps({"accepted": manifest.get("accepted", {}), "errors": len(manifest["errors"])}, indent=2))

if __name__ == "__main__":
    main()
