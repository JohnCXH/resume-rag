import re

import pytest
from conftest import ROOT

from app.kb import KBError, load_kb, parse_document

DOC = """---
title: Example
status: approved
---

# Example

Intro text before the first section is ignored.

## First section

Line one.
### A sub-heading stays inside its section

## Second: with punctuation!

Body two.

## Unfinished

TODO(John): fill this in

## Commented

Kept <!-- dropped --> text.
"""


def test_sections_become_chunks():
    chunks = parse_document(DOC, "folder/example")
    assert [c.id for c in chunks] == [
        "folder/example#first-section",
        "folder/example#second-with-punctuation",
        "folder/example#commented",
    ]
    assert "sub-heading" in chunks[0].content
    assert chunks[0].title == "Example"
    assert chunks[2].content == "Kept  text."


def test_drafts_are_never_loaded():
    assert parse_document(DOC.replace("status: approved", "status: draft"), "x") == []
    assert parse_document(DOC.replace("status: approved\n", ""), "x") == []


def test_windows_line_endings():
    assert len(parse_document(DOC.replace("\n", "\r\n"), "x")) == 3


def test_duplicate_headings_are_an_error():
    doc = "---\ntitle: T\nstatus: approved\n---\n## Same\na\n## Same\nb\n"
    with pytest.raises(KBError):
        parse_document(doc, "x")


def test_content_hash_changes_with_content():
    a, b = parse_document(DOC, "x")[:2]
    assert a.content_hash != b.content_hash
    assert a.content_hash == parse_document(DOC, "x")[0].content_hash


# Guardrails on the real knowledge base: everything approved is public through the chatbot.

REAL = load_kb(ROOT / "kb")


def test_real_kb_loads():
    assert len(REAL) >= 30
    assert len({c.id for c in REAL}) == len(REAL)


@pytest.mark.parametrize(
    "pattern",
    [r"\+?60[\s-]?1\d[\s-]?\d{3,4}[\s-]?\d{4}", r"111[\s-]?066", r"TODO\(", r"(?i)claude code", r"(?i)salary is"],
)
def test_no_private_or_unreviewed_text(pattern):
    leaks = [c.id for c in REAL if re.search(pattern, c.content) or re.search(pattern, c.heading)]
    assert not leaks, f"{pattern} found in {leaks}"
