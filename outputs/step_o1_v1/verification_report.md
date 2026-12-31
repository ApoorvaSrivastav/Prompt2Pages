# Step O1 — document-level feature aggregation

Status: **PASS**

- Documents: 1613 (tier 1=68, tier 2=1545)
- Original chunks: 8252
- Feature availability: `{"centroid_margin": 1613, "pg2_max": 1613, "protectai_max": 1613, "rel_max": 1613, "unrel_max": 1613}`
- Missingness: `{"centroid_margin": 0, "pg2_max": 0, "protectai_max": 0, "rel_max": 0, "unrel_max": 0}`
- J5 bands: `{"B1_LOWEST": 323, "B2_LOW": 322, "B3_MIDDLE": 323, "B4_HIGH": 322, "B5_HIGHEST": 323}`

L2 `active_candidate` is the O1 population flag. The historical L2 `stage1_pass` field is preserved unchanged; the in-memory J4 adapter is documented in the O1 implementation. Window-level N2.5 outputs were not consumed.
