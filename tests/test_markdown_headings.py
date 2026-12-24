from prompt2pages.data.markdown_headings import extract_headings


def test_nested_atx_paths_and_offsets_preserve_source():
    text = "# Root\n\n## Child π\nbody\n### Grand\n"
    index = extract_headings(text)
    assert [(h.text, h.level, h.start_offset, h.end_offset) for h in index.headings] == [
        ("Root", 1, 0, 6), ("Child π", 2, 8, 18), ("Grand", 3, 24, 33)
    ]
    assert index.headings[2].section_path == ("Root", "Child π", "Grand")
    assert index.at(text.index("body"))[-1].text == "Child π"
    assert text[index.headings[1].start_offset:index.headings[1].end_offset] == "## Child π"


def test_setext_and_repeated_names():
    text = "Title\n=====\n\n## Same\n\n### Same\n"
    index = extract_headings(text)
    assert [(h.text, h.level) for h in index.headings] == [("Title", 1), ("Same", 2), ("Same", 3)]
    assert index.headings[2].section_path == ("Title", "Same", "Same")


def test_fenced_heading_like_lines_are_not_headings():
    text = "# Real\n```md\n# Fake\n## Also fake\n```\n## Next\n"
    index = extract_headings(text)
    assert [h.text for h in index.headings] == ["Real", "Next"]


def test_frontmatter_empty_and_no_heading_documents():
    frontmatter = "---\ntitle: π\n---\nbody\n"
    assert extract_headings(frontmatter).headings == ()
    assert extract_headings("").headings == ()
    assert extract_headings("plain text").headings == ()
