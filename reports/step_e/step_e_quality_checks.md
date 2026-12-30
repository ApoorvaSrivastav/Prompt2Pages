# Step E quality checks

The Step E exporter fails closed before writing either output when any check
fails. A failure names the check and stops the run; affected IDs are retained
in the in-memory failure context and are not silently repaired.

- frozen C3/C5 and Step D checksums and row counts;
- unique chunk IDs and valid parent document IDs;
- retained `possibly_relevant` membership and no discarded IDs;
- exact mapping to frozen C5 chunks;
- bounded previous/next relationships: previous suffix 1,200 and next prefix
  1,200 according to Step D v4's frozen ordering;
- exact chunk-content uniqueness in the pilot;
- non-empty target text;
- technical/schema-failure inclusion in the eligible frame (943 rows);
- source-proportional allocation and source-family counts;
- maximum one chunk per parent in the 50-row pilot;
- document concentration and unique selected IDs;
- deterministic seed/algorithm and deterministic annotation order;
- exact blinded CSV schema and initially blank annotation fields;
- exact CSV/provenance ID mapping and exported row counts;
- frozen C3/C5 hashes unchanged at export time.

The initial pilot's class-concentration check is intentionally deferred: human
labels do not exist yet. After annotation, class-specific source concentration
must be calculated from the provenance join and reviewed before selecting the
next batch.
