"""Knowledge base loader: Markdown files in kb/ -> one chunk per '## ' section.

Only files whose front matter says `status: approved` are loaded, and sections containing
`TODO(` are skipped, so nothing unreviewed can reach the public chatbot.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SKIP_FILES = {"README.md"}
TODO_MARKER = "TODO("


class KBError(ValueError):
    """The knowledge base is malformed."""


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    heading: str
    content: str

    @property
    def text_for_embedding(self) -> str:
        # The title and heading give a short section the context it needs to be found.
        return f"{self.title}: {self.heading}\n{self.content}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text_for_embedding.encode("utf-8")).hexdigest()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        raise KBError("unterminated front matter")
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise KBError(f"bad front matter line: {line!r}")
        meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[end + len("\n---\n") :]


def _sections(body: str) -> Iterator[tuple[str, str]]:
    heading: str | None = None
    lines: list[str] = []
    for line in body.split("\n"):
        if line.startswith("## "):
            if heading is not None:
                yield heading, "\n".join(lines)
            heading, lines = line[3:].strip(), []
        elif heading is not None:
            lines.append(line)
    if heading is not None:
        yield heading, "\n".join(lines)


def parse_document(text: str, source: str) -> list[Chunk]:
    text = text.replace("\r\n", "\n")
    meta, body = parse_front_matter(text)
    if meta.get("status") != "approved":
        return []
    title = meta.get("title")
    if not title:
        raise KBError(f"{source}: missing title")
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)

    chunks: list[Chunk] = []
    for heading, content in _sections(body):
        content = content.strip()
        if not content or TODO_MARKER in heading or TODO_MARKER in content:
            continue
        chunk_id = f"{source}#{slugify(heading)}"
        if any(c.id == chunk_id for c in chunks):
            raise KBError(f"duplicate section id {chunk_id}")
        chunks.append(Chunk(chunk_id, source, title, heading, content))
    return chunks


def load_kb(root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        if path.name in SKIP_FILES:
            continue
        source = path.relative_to(root).with_suffix("").as_posix()
        chunks.extend(parse_document(path.read_text(encoding="utf-8"), source))
    return chunks
