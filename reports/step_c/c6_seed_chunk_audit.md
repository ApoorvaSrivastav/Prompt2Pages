# Step C6 — Seed Chunk Quality Audit

## Methodology

This audit inspected the immutable C3 parent Parquet, the immutable C5 chunk
Parquet, and the C5 manifest. It used a fixed sampling seed of `20261224` and
selected five chunks from each source family: GitHub, LessWrong, and arXiv.

Within each source family, the deterministic selection attempted to include a
first chunk, middle chunk, last chunk, multi-heading chunk, and structured
Markdown chunk, while avoiding repeated parent documents. Each sampled chunk was
checked against its parent text and neighboring chunks.

The audit did not assign semantic safety labels and did not modify any C3/C5
artifact.

## Sample and results

| Source | Sampled | PASS | MINOR_ISSUE | MAJOR_ISSUE | UNUSABLE |
|---|---:|---:|---:|---:|---:|
| GitHub | 5 | 2 | 3 | 0 | 0 |
| LessWrong | 5 | 2 | 3 | 0 | 0 |
| arXiv | 5 | 2 | 3 | 0 | 0 |
| **Total** | **15** | **6** | **9** | **0** | **0** |

All 15 chunks were traceable to their parent documents. Content substring,
offset, heading-reference, and token-budget checks passed for every sample.
The maximum complete E5 input was 512 tokens.

## Observed issues

### Context fragmentation — 8 chunks

Several chunks begin or end in the middle of a sentence, HTML element, link,
transcript, or terminal section. This is an expected consequence of tokenizer
windows and does not represent content loss. The most noticeable cases were:

- GitHub contributor/HTML chunks beginning inside an existing link or HTML tag.
- Short terminal chunks containing only a repository link or footnote material.
- LessWrong chunks beginning mid-paragraph or mid-transcript.
- An arXiv chunk crossing a page transition while beginning in extracted text.

These are traceable and remain usable, but some are weaker as isolated context.

### Table fragmentation — 1 chunk

The LessWrong structured sample contains Markdown table rows without the table
header because the chunk begins in the middle of the table. The row text is
preserved exactly and neighboring chunks provide additional context. This is a
minor usability limitation, not corruption.

### PDF page/extraction artefacts — 3 chunks

The arXiv samples expose page-label headings such as `Page 14`, `Page 15`, and
`Page 22`. These are represented accurately by the heading metadata but are
navigation/extraction markers rather than conceptual paper sections. One sample
also shows PDF column interleaving and hyphenation. The source Markdown itself
contains extraction caveats, and the chunker preserves those artefacts rather
than silently normalizing them.

## Representative examples

### GitHub

`47f6db3329bd6dedebd0ebf184444204e97fd71c8f31425f1a4864339f4aa3cd` is the
first chunk of the Awesome LLMSecOps README. It preserves HTML, image links, and
the `🚀 Awesome LLMSecOps` heading. Its active section is empty because the
source begins with HTML before the first heading; heading references still list
the headings represented inside the chunk.

`1ecaca5fc2590d69dd56f7e3220b20fa5f49523b1015ffaee5a1e91e8beec61f` is a
terminal chunk crossing `Contributors`, `Author`, and `License`. It begins inside
a contributor link, but its offsets and exact source substring are valid.

### LessWrong

`4690e4c3d01c4905f63a48000334fb65785b73f425f18b56ff48ff7c3633d833` preserves
the title, author metadata, URL, article introduction, and initial headings. The
metadata lines are retained as source content and are not misclassified as
headings.

`2bb0b9a8bcb1fe9f1d66472c201ba97c1907b703af28542af6098518f8fc7964` contains
an exact Markdown table fragment. Its heading metadata is correct, but the table
header is in a neighboring chunk.

### arXiv

`8bed08277e6b719f3b7a8cf306fa48a6afde0abaeb15dfcbe275271df824a7d9` preserves
YAML-like frontmatter, the paper title, abstract start, and the transition to
`Page 1`.

`52098ee3fb5fee01de2bc93629adffbc59c579524104684555698ba9586b9218` crosses
the extracted `Page 14`/`Page 15` transition. The page headings are accurately
listed as represented headings, while the report records that they are PDF
extraction artefacts.

## Acceptance criteria

1. Parent traceability: **PASS**.
2. Offset and content preservation: **PASS** for all 15 samples.
3. Complete E5 input budget: **PASS**, maximum observed 512.
4. Critical content corruption: **not found**.
5. Heading metadata: **sufficiently accurate**; no heading errors observed.
6. Minor extraction limitations: **documented**.
7. Unresolved major issue affecting Step D: **none found**.

## Recommendation

**Step C can be frozen with documented minor limitations.** The C5 chunks are
suitable inputs for later embedding generation and inspection. Downstream users
should retain the source-family and heading-reference metadata, and should be
aware that arXiv page headings and PDF extraction artefacts are not necessarily
semantic section boundaries. No corrective regeneration is recommended from this
sample audit.
