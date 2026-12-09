"""Normalize VK collector exports using a stable, secret pseudonymization key.

Run from the repository root with VK_PSEUDONYM_KEY set in the environment:

    python -m ingest.app.normalize posts data/run_.../posts.jsonl > normalized-posts.jsonl
    python -m ingest.app.normalize comments data/run_.../comments.jsonl > normalized-comments.jsonl

The same key must be used for posts and comments to preserve author linkage.
Text cleaning does not remove all personal information from free-form text.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
import hmac
import json
import os
from pathlib import Path
import re
import sys
import unicodedata


VK_MENTION = re.compile(r"\[(id|club|public|event)\d+\|([^\]\r\n]+)\]", re.IGNORECASE)
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)


def clean_text(text: str | None) -> str:
    text = unicodedata.normalize("NFC", unescape(text or ""))
    text = VK_MENTION.sub(
        lambda match: "@user" if match[1].lower() == "id" else match[2], text
    )
    text = URL.sub(" ", text)
    text = "".join(
        " " if char.isspace() else char
        for char in text
        if char.isspace() or unicodedata.category(char) not in {"Cc", "Cf"}
    )
    return " ".join(text.split())


def _author_id(raw_id: int | None, key: bytes) -> str | None:
    if not raw_id:
        return None
    if not key:
        raise ValueError("pseudonymization key must not be empty")
    return hmac.new(key, f"vk:author:{raw_id}".encode("ascii"), sha256).hexdigest()


def _group_id(record: dict) -> int:
    if record.get("_group_id") is not None:
        return int(record["_group_id"])
    return abs(int(record["owner_id"]))


def _common(record: dict, group_id: int, post_id: int, collected_at: str | None, key: bytes) -> dict:
    created_at = datetime.fromtimestamp(record["date"], timezone.utc)
    return {
        "group_id": group_id,
        "post_id": post_id,
        "author_id": _author_id(record.get("from_id"), key),
        "created_at": created_at.isoformat(),
        "collected_at": collected_at,
        "text": clean_text(record.get("text")),
    }


def _count(record: dict, field: str) -> int:
    return int((record.get(field) or {}).get("count") or 0)


def normalize_post(post: dict, key: bytes) -> dict:
    normalized = _common(post, _group_id(post), int(post["id"]), post.get("_collected_at"), key)
    normalized.update({field: _count(post, field) for field in ("likes", "reposts", "views", "comments")})
    return normalized


def normalize_comments(root: dict, key: bytes):
    """Yield the root comment and any replies as separate records."""
    group_id = _group_id(root)
    post_id = int(root["post_id"])
    pending = [(root, None, root.get("_collected_at"))]

    while pending:
        comment, parent_id, collected_at = pending.pop()
        comment_id = int(comment["id"])
        collected_at = comment.get("_collected_at") or collected_at
        parents = comment.get("parents_stack") or []
        normalized = _common(comment, group_id, post_id, collected_at, key)
        normalized.update(
            comment_id=comment_id,
            parent_comment_id=int(parents[-1]) if parents else parent_id,
            likes=_count(comment, "likes"),
        )
        yield normalized

        replies = (comment.get("thread") or {}).get("items") or []
        pending.extend((reply, comment_id, collected_at) for reply in reversed(replies))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=("posts", "comments"))
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    secret = os.environ.get("VK_PSEUDONYM_KEY")
    if not secret:
        parser.error("set VK_PSEUDONYM_KEY to a secret key")

    key = secret.encode("utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    with args.input.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("expected a JSON object")
                records = (normalize_post(raw, key),) if args.kind == "posts" else normalize_comments(raw, key)
                for record in records:
                    print(json.dumps(record, ensure_ascii=False))
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError, OSError):
                parser.exit(1, f"{args.input}:{line_number}: invalid VK record\n")


if __name__ == "__main__":
    main()
