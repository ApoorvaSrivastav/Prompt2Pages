#!/usr/bin/env python3
"""Collect manually selected LessWrong posts into the Prompt2Pages seed-page layout.

Input CSV columns: url,search_query
Shared manifest columns: filename,source,url,search_query. Paths default to this
repository's data/seeds layout; each run still accepts explicit path overrides.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

API_URL = "https://www.lesswrong.com/graphql"
USER_AGENT = "Prompt2Pages research data collection"
SOURCE_NAME = "LessWrong"
MANIFEST_FIELDS = ["filename", "source", "url", "search_query"]
ERROR_FIELDS = ["url", "search_query", "error_type", "error", "failed_at_utc"]

GRAPHQL_QUERY = """
query GetLessWrongPost($postId: String!) {
  post(input: {selector: {_id: $postId}}) {
    result {
      _id
      title
      pageUrl
      postedAt
      user { username }
      contents { markdown }
    }
  }
}
"""

LOGGER = logging.getLogger("collect_lesswrong")


def extract_post_id(url: str) -> str:
    value = (url or "").strip()
    if not value:
        raise ValueError("url is empty")
    parsed = urlparse(value if "://" in value else f"https://{value}")
    if parsed.netloc and not (
        parsed.netloc == "lesswrong.com" or parsed.netloc.endswith(".lesswrong.com")
    ):
        raise ValueError(f"URL is not a LessWrong URL: {value}")
    match = re.search(r"/posts/([A-Za-z0-9]+)/?", parsed.path)
    if not match:
        raise ValueError(f"could not extract a post ID from LessWrong URL: {value}")
    return match.group(1)


def read_candidates(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        handle.seek(0)
        reader = csv.DictReader(handle, dialect=dialect)
        header_map = {
            (header or "").strip().casefold(): header
            for header in (reader.fieldnames or [])
        }
        missing = {"url", "search_query"} - set(header_map)
        if missing:
            raise ValueError(
                f"Input CSV missing columns: {', '.join(sorted(missing))}. "
                "Required columns: url,search_query"
            )
        rows = [
            {
                "url": row.get(header_map.get("url", ""), ""),
                "search_query": row.get(header_map.get("search_query", ""), ""),
            }
            for row in reader
        ]

    candidates: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        normalized = {
            (key or "").strip(): (value or "").strip()
            for key, value in row.items()
        }
        try:
            post_id = extract_post_id(normalized.get("url", ""))
            if not normalized.get("search_query"):
                raise ValueError("search_query is empty")
        except ValueError as exc:
            LOGGER.warning("Skipping input line %d: %s", line_number, exc)
            continue
        if post_id in seen_ids:
            LOGGER.info("Skipping duplicate post ID on line %d: %s", line_number, post_id)
            continue
        seen_ids.add(post_id)
        normalized["_post_id"] = post_id
        candidates.append(normalized)
    return candidates


def fetch_post(
    session: requests.Session,
    post_id: str,
    *,
    max_retries: int,
    retry_delay: float,
    timeout: float,
) -> dict[str, Any]:
    payload = {"query": GRAPHQL_QUERY, "variables": {"postId": post_id}}
    for attempt in range(max_retries + 1):
        try:
            response = session.post(API_URL, json=payload, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_retries:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else retry_delay * (2**attempt)
                LOGGER.warning("HTTP %s for %s; retrying in %.1fs", response.status_code, post_id, wait)
                time.sleep(wait)
                continue

            response.raise_for_status()
            body = response.json()
            if body.get("errors"):
                messages = "; ".join(str(e.get("message", e)) for e in body["errors"])
                raise RuntimeError(f"LessWrong GraphQL error for {post_id}: {messages}")

            post = ((body.get("data") or {}).get("post") or {}).get("result")
            if not post:
                raise LookupError(f"LessWrong returned no post for ID {post_id}")
            markdown = ((post.get("contents") or {}).get("markdown") or "").strip()
            if not markdown:
                raise ValueError(f"LessWrong post {post_id} has no Markdown body")
            post["markdown"] = markdown
            return post

        except (requests.Timeout, requests.ConnectionError):
            if attempt == max_retries:
                raise
            wait = retry_delay * (2**attempt)
            LOGGER.warning("Network error for %s; retrying in %.1fs", post_id, wait)
            time.sleep(wait)
    raise RuntimeError(f"Retry limit reached for post {post_id}")


def find_next_number(github_dir: Path, lesswrong_dir: Path, start_index: int) -> int:
    highest = start_index - 1
    for folder in (github_dir, lesswrong_dir):
        if folder.exists():
            for path in folder.glob("Repo_*.md"):
                match = re.fullmatch(r"Repo_(\d+)\.md", path.name)
                if match:
                    highest = max(highest, int(match.group(1)))
    return highest + 1


def write_post_markdown(
    post: dict[str, Any],
    *,
    filename: str,
    original_url: str,
    search_query: str,
    destination: Path,
) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {destination}")
    author = (post.get("user") or {}).get("username") or "Unknown"
    title = (post.get("title") or "Untitled LessWrong post").strip()
    posted_at = post.get("postedAt") or "Unknown"
    lines = [
        f"# {title}", "",
        f"- **Filename:** {filename}",
        f"- **Source:** {SOURCE_NAME}",
        f"- **URL:** {original_url}",
        f"- **Search query:** {search_query}",
        f"- **Author:** {author}",
        f"- **Posted at:** {posted_at}",
        f"- **Post ID:** {post.get('_id', '')}",
        "", "---", "", post["markdown"].rstrip(), "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")


def update_manifest(path: Path, new_rows: list[dict[str, str]]) -> None:
    if not new_rows:
        return
    existing_rows: list[dict[str, str]] = []
    delimiter = ","
    if path.exists() and path.stat().st_size:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
            delimiter = dialect.delimiter
            reader = csv.DictReader(handle, dialect=dialect)
            actual_fields = reader.fieldnames or []
            if actual_fields != MANIFEST_FIELDS:
                raise ValueError(
                    f"Manifest schema mismatch. Expected {','.join(MANIFEST_FIELDS)}; "
                    f"found {','.join(actual_fields)}. No manifest changes written."
                )
            existing_rows = list(reader)

    by_filename = {
        row.get("filename", ""): {field: row.get(field, "") for field in MANIFEST_FIELDS}
        for row in existing_rows if row.get("filename")
    }
    for row in new_rows:
        by_filename[row["filename"]] = row

    def sort_key(row: dict[str, str]) -> int:
        match = re.fullmatch(r"Repo_(\d+)\.md", row.get("filename", ""))
        return int(match.group(1)) if match else sys.maxsize

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(sorted(by_filename.values(), key=sort_key))
    temp_path.replace(path)


def append_errors(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)


def resolve_path(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=Path("data/seeds/raw_sources/seed_pages/lesswrong_candidates.csv"),
        help="CSV with url,search_query columns",
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument(
        "--github-dir", type=Path,
        default=Path("data/seeds/raw_sources/seed_pages/github"),
    )
    parser.add_argument(
        "--lesswrong-dir", type=Path,
        default=Path("data/seeds/raw_sources/seed_pages/LessWrong"),
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/seeds/seed_sources.csv"),
    )
    parser.add_argument("--start-index", type=int, default=31)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    root = args.repo_root.resolve()
    input_path = resolve_path(root, args.input)
    github_dir = resolve_path(root, args.github_dir)
    lesswrong_dir = resolve_path(root, args.lesswrong_dir)
    manifest_path = resolve_path(root, args.manifest)

    if not input_path.is_file():
        LOGGER.error("Input CSV does not exist: %s", input_path)
        return 2
    try:
        candidates = read_candidates(input_path)
    except (OSError, ValueError) as exc:
        LOGGER.error("Invalid input CSV: %s", exc)
        return 2
    if not candidates:
        LOGGER.error("No valid LessWrong candidates found")
        return 2

    next_number = find_next_number(github_dir, lesswrong_dir, args.start_index)
    LOGGER.info("Validated %d unique candidates; next Repo number is %03d", len(candidates), next_number)

    if args.dry_run:
        for offset, candidate in enumerate(candidates):
            print(f"Repo_{next_number + offset:03d}.md  {candidate['url']}  [{candidate['search_query']}]")
        print(f"Output directory: {lesswrong_dir}")
        print(f"Manifest: {manifest_path}")
        return 0

    lesswrong_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    })
    manifest_rows: list[dict[str, str]] = []
    error_rows: list[dict[str, str]] = []

    for offset, candidate in enumerate(candidates):
        filename = f"Repo_{next_number + offset:03d}.md"
        original_url = candidate["url"]
        search_query = candidate["search_query"]
        try:
            post = fetch_post(
                session, candidate["_post_id"],
                max_retries=args.max_retries,
                retry_delay=args.retry_delay,
                timeout=args.timeout,
            )
            write_post_markdown(
                post, filename=filename, original_url=original_url,
                search_query=search_query, destination=lesswrong_dir / filename,
            )
            manifest_rows.append({
                "filename": filename,
                "source": SOURCE_NAME,
                "url": original_url,
                "search_query": search_query,
            })
            LOGGER.info("Saved %s", lesswrong_dir / filename)
        except Exception as exc:
            LOGGER.exception("Failed to collect %s", original_url)
            error_rows.append({
                "url": original_url,
                "search_query": search_query,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        time.sleep(max(args.request_delay, 0.0))

    try:
        update_manifest(manifest_path, manifest_rows)
    except (OSError, ValueError) as exc:
        LOGGER.exception("Could not update manifest: %s", exc)
        return 2

    append_errors(lesswrong_dir / "collection_errors.csv", error_rows)
    LOGGER.info(
        "Finished: %d saved, %d failed. Posts: %s; manifest: %s",
        len(manifest_rows), len(error_rows), lesswrong_dir, manifest_path,
    )
    return 1 if error_rows else 0


if __name__ == "__main__":
    sys.exit(main())
