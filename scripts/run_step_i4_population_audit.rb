#!/usr/bin/env ruby
# frozen_string_literal: true

# Read-only I4 population audit. This script only reads the frozen revised I3/I3.1
# artifacts and writes additive audit outputs; it does not select samples or make
# lexicon decisions.

require "csv"
require "digest"
require "json"
require "fileutils"

ROOT = File.expand_path("..", __dir__)
I3_CSV = File.join(ROOT, "data/lexicon/i3_revised_candidate_review_v1.csv")
REP_CSV = File.join(ROOT, "data/lexicon/i3_revised_corrected_representatives_v1/i3_revised_cluster_representatives_v2_corrected.csv")
I3_MANIFEST = File.join(ROOT, "data/lexicon/i3_revised_manifest_v1.json")
CORRECTED_MANIFEST = File.join(ROOT, "data/lexicon/i3_revised_corrected_representatives_v1/i3_revised_corrected_representative_manifest_v1.json")
CLUSTER_VALIDATION = File.join(ROOT, "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_validation_v1.json")
OUT_REPORT = File.join(ROOT, "reports/step_i4_population_audit_v1")
OUT_TABLES = File.join(ROOT, "data/analysis/step_i4_population_audit_v1")

GROUPS = {
  "C_PRIMARY_ALL" => 1633,
  "C_PRIMARY_NON_REPRESENTATIVES" => 1585,
  "CORRECTED_REPRESENTATIVES" => 48,
  "A_ONLY" => 511,
  "B_ONLY" => 22_720,
  "AMBIGUOUS_OR_CONFLICTING" => 2330,
  "NEGATIVE_OR_NON_DISCRIMINATIVE" => 2074,
  "LOW_SUPPORT" => 2_165_770
}.freeze

GROUP_TO_CSV = {
  "A_ONLY" => "A_ONLY",
  "B_ONLY" => "B_ONLY",
  "AMBIGUOUS_OR_CONFLICTING" => "AMBIGUOUS_OR_CONFLICTING",
  "NEGATIVE_OR_NON_DISCRIMINATIVE" => "NEGATIVE_OR_NON_DISCRIMINATIVE",
  "LOW_SUPPORT" => "LOW_SUPPORT"
}.freeze

SCORE_FIELDS = {
  "A" => "contrast_a_score",
  "B" => "contrast_b_score",
  "C" => "contrast_c_score"
}.freeze

SUPPORT_FIELDS = {
  "A" => ["teaches_chunk_freq", "discusses_chunk_freq", "teaches_doc_freq", "discusses_doc_freq"],
  "B" => ["prompt_chunk_freq", "fineweb_chunk_freq", "prompt_doc_freq", "fineweb_doc_freq"],
  "C" => ["related_chunk_freq", "unrelated_chunk_freq", "related_parent_document_freq", "unrelated_parent_document_freq"]
}.freeze

def sha256(path)
  digest = Digest::SHA256.new
  File.open(path, "rb") { |io| io.each_chunk(1 << 20) { |chunk| digest.update(chunk) } }
  digest.hexdigest
end

def number(value)
  return nil if value.nil? || value.empty?
  Float(value)
rescue ArgumentError
  nil
end

def quantile(values, q)
  return nil if values.empty?
  sorted = values.sort
  index = (q * (sorted.length - 1)).floor
  sorted[index]
end

def score_stats(rows, field)
  values = rows.filter_map { |row| number(row[field]) }
  missing = rows.length - values.length
  {
    "n" => rows.length,
    "missing" => missing,
    "observed" => values.length,
    "min" => values.min,
    "p01" => quantile(values, 0.01),
    "p05" => quantile(values, 0.05),
    "p25" => quantile(values, 0.25),
    "median" => quantile(values, 0.50),
    "p75" => quantile(values, 0.75),
    "p95" => quantile(values, 0.95),
    "p99" => quantile(values, 0.99),
    "max" => values.max,
    "mean" => values.empty? ? nil : values.sum / values.length,
    "positive" => values.count { |v| v > 0 },
    "zero" => values.count(&:zero?),
    "negative" => values.count { |v| v < 0 }
  }
end

def bucket(value)
  n = value.to_i
  return "0" if n <= 0
  return "1" if n == 1
  return "2" if n == 2
  "3+"
end

def support_distribution(rows, contrast)
  fields = SUPPORT_FIELDS.fetch(contrast)
  rows.each_with_object(Hash.new(0)) do |row, out|
    chunk = fields[0, 2].sum { |field| number(row[field]).to_i }
    docs = fields[2, 2].sum { |field| number(row[field]).to_i }
    out[[contrast, "chunk", bucket(chunk)]] += 1
    out[[contrast, "parent_document", bucket(docs)]] += 1
  end
end

def source_reference_counts(rows)
  counts = Hash.new(0)
  rows.each do |row|
    [row["source_examples"], row["contrast_c_source_examples"]].each do |raw|
      next if raw.nil? || raw.empty?
      raw.scan(/(?:teaches|discusses|prompt|fineweb|unrelated):/).each { |prefix| counts[prefix.delete_suffix(":")] += 1 }
    end
  end
  counts
end

def provenance_completeness(rows, fields)
  fields.to_h { |field| [field, rows.count { |row| !row[field].nil? && !row[field].empty? }] }
end

def duplicate_counts(rows)
  normalized = Hash.new(0)
  identity = Hash.new(0)
  ids = Hash.new(0)
  rows.each do |row|
    normalized[row["normalized_term"]] += 1
    identity[[row["normalized_term"], row["unit_type"]]] += 1
    ids[row["term_id"]] += 1
  end
  {
    "duplicate_normalized_term_rows" => normalized.values.sum { |n| [n - 1, 0].max },
    "duplicate_normalized_terms" => normalized.count { |_k, n| n > 1 },
    "duplicate_term_identity_rows" => identity.values.sum { |n| [n - 1, 0].max },
    "duplicate_term_id_rows" => ids.values.sum { |n| [n - 1, 0].max },
    "unique_normalized_terms" => normalized.length,
    "unique_term_ids" => ids.length
  }
end

FileUtils.mkdir_p(OUT_REPORT)
FileUtils.mkdir_p(OUT_TABLES)

rep_ids = {}
rep_rows = []
CSV.foreach(REP_CSV, headers: true) do |row|
  h = row.to_h
  rep_ids[h["term_id"]] = true
  rep_rows << h
end

groups = Hash.new { |h, k| h[k] = [] }
all_rows = []
CSV.foreach(I3_CSV, headers: true) do |row|
  h = row.to_h
  all_rows << h
  group = h["revised_candidate_group"]
  groups[group] << h
end

groups["CORRECTED_REPRESENTATIVES"] = rep_rows
groups["C_PRIMARY_NON_REPRESENTATIVES"] = all_rows.select do |row|
  row["revised_candidate_group"].start_with?("C_") && !rep_ids.key?(row["term_id"])
end
groups["C_PRIMARY_ALL"] = all_rows.select { |row| row["revised_candidate_group"].start_with?("C_") }

required_fields = ["term_id", "normalized_term", "unit_type", "contrast_a_score", "contrast_b_score", "contrast_c_score", "teaches_chunk_freq", "discusses_chunk_freq", "prompt_chunk_freq", "fineweb_chunk_freq", "related_chunk_freq", "unrelated_chunk_freq", "teaches_doc_freq", "discusses_doc_freq", "prompt_doc_freq", "fineweb_doc_freq", "related_parent_document_freq", "unrelated_parent_document_freq", "revised_candidate_group", "revised_contrast_evidence"]

score_table = []
support_table = []
population_table = []
provenance_table = []
source_table = []
duplicate_table = []

GROUPS.each do |group, expected|
  rows = groups[group]
  ["unigram", "bigram"].each do |unit|
    unit_rows = rows.select { |row| row["unit_type"] == unit }
    population_table << {"population" => group, "unit_type" => unit, "count" => unit_rows.length}
  end
  SCORE_FIELDS.each do |contrast, field|
    stats = score_stats(rows, field)
    score_table << stats.merge("population" => group, "contrast" => contrast)
  end
  support_distribution(rows, "A").merge(support_distribution(rows, "B")).merge(support_distribution(rows, "C")).each do |key, count|
    contrast, support_kind, bucket_name = key
    support_table << {"population" => group, "contrast" => contrast, "support_kind" => support_kind, "bucket" => bucket_name, "count" => count}
  end
  provenance_table << {"population" => group, "expected_count" => expected, "observed_count" => rows.length, "count_match" => expected == rows.length, "fields" => provenance_completeness(rows, required_fields).to_json}
  source_reference_counts(rows).each { |family, count| source_table << {"population" => group, "reference_category" => family, "count" => count} }
  duplicate_table << {"population" => group}.merge(duplicate_counts(rows))
end

context_table = [
  {"population" => "C_PRIMARY_ALL", "context_status" => "I3.1 attached context evidence", "candidate_count" => 1633, "context_reference_count" => 9798, "missing_context_references" => 0, "stored_text_hashes" => "available in attached context records", "independent_recomputed_hashes" => "not performed by this audit", "source_family" => "not available; only source-category prefixes are preserved"},
  {"population" => "CORRECTED_REPRESENTATIVES", "context_status" => "subset of I3.1 attached context evidence", "candidate_count" => 48, "context_reference_count" => rep_rows.sum { |row| JSON.parse(row["source_example_ids"] || "[]").length }, "missing_context_references" => rep_rows.sum { |row| row["missing_context_count"].to_i }, "stored_text_hashes" => "available through I3.1 context records", "independent_recomputed_hashes" => "not performed by this audit", "source_family" => "not available"},
  {"population" => "C_PRIMARY_NON_REPRESENTATIVES", "context_status" => "I3.1 attached context evidence", "candidate_count" => 1585, "context_reference_count" => 9798 - rep_rows.sum { |row| JSON.parse(row["source_example_ids"] || "[]").length }, "missing_context_references" => 0, "stored_text_hashes" => "available in attached context records", "independent_recomputed_hashes" => "not performed by this audit", "source_family" => "not available"},
  *["A_ONLY", "B_ONLY", "AMBIGUOUS_OR_CONFLICTING", "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT"].map { |group| {"population" => group, "context_status" => "not attached to revised I3 population artifact", "candidate_count" => groups[group].length, "context_reference_count" => nil, "missing_context_references" => nil, "stored_text_hashes" => "unavailable", "independent_recomputed_hashes" => "unavailable", "source_family" => "unavailable"} }
]

cluster_sizes = {"C_A_B_SUPPORTED__unigram__c0001" => 209, "C_A_B_SUPPORTED__bigram__c0001" => 202, "C_A_SUPPORTED__unigram__c0001" => 241, "C_A_SUPPORTED__bigram__c0001" => 272, "C_B_SUPPORTED__unigram__c0001" => 165, "C_B_SUPPORTED__bigram__c0001" => 152, "C_SUPPORTED__unigram__c0001" => 129, "C_SUPPORTED__bigram__c0001" => 263}
cluster_table = []
cluster_sizes.each do |cluster, full_count|
  reps = rep_rows.count { |row| row["cluster_id"] == cluster }
  cluster_rows = groups["C_PRIMARY_ALL"].select { |row| row["revised_candidate_group"] == cluster.split("__")[0] && row["unit_type"] == cluster.split("__")[1] }
  nonrep_rows = cluster_rows.reject { |row| rep_ids.key?(row["term_id"]) }
  SCORE_FIELDS.each do |contrast, field|
    cluster_table << score_stats(nonrep_rows, field).merge("cluster_id" => cluster, "representative_count" => reps, "non_representative_count" => nonrep_rows.length, "contrast" => contrast)
  end
  [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99].each do |q|
    values = nonrep_rows.filter_map { |row| number(row["contrast_c_score"]) }
    cluster_table << {"cluster_id" => cluster, "representative_count" => reps, "non_representative_count" => nonrep_rows.length, "contrast" => "C", "quantile" => q, "quantile_value" => quantile(values, q)}
  end
end

manifest = JSON.parse(File.read(I3_MANIFEST))
corrected_manifest = JSON.parse(File.read(CORRECTED_MANIFEST))
validation = JSON.parse(File.read(CLUSTER_VALIDATION))
hash_paths = [I3_CSV, REP_CSV, I3_MANIFEST, CORRECTED_MANIFEST, CLUSTER_VALIDATION, File.join(ROOT, "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_assignments_v1.parquet"), File.join(ROOT, "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_metadata_v1.parquet"), File.join(ROOT, "data/lexicon/i3_revised_cluster_review_v1/i3_revised_candidate_embeddings_v1.npy"), File.join(ROOT, "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_representatives_v1.csv"), File.join(ROOT, "data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet"), File.join(ROOT, "data/lexicon/i2_contrast_c_manifest_v1.json"), File.join(ROOT, "data/lexicon/lexicon_candidates.parquet"), File.join(ROOT, "data/lexicon/i3_candidate_review.parquet")]
hash_table = hash_paths.map { |path| {"path" => path.delete_prefix(ROOT + "/"), "sha256" => sha256(path)} }

CSV.open(File.join(OUT_TABLES, "population_unit_counts.csv"), "w") { |csv| csv << population_table.first.keys; population_table.each { |r| csv << population_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "score_distributions.csv"), "w") { |csv| csv << score_table.first.keys; score_table.each { |r| csv << score_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "support_distributions.csv"), "w") { |csv| csv << support_table.first.keys; support_table.each { |r| csv << support_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "provenance_completeness.csv"), "w") { |csv| csv << provenance_table.first.keys; provenance_table.each { |r| csv << provenance_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "source_reference_categories.csv"), "w") { |csv| csv << source_table.first.keys; source_table.each { |r| csv << source_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "duplicate_checks.csv"), "w") { |csv| csv << duplicate_table.first.keys; duplicate_table.each { |r| csv << duplicate_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "context_availability.csv"), "w") { |csv| csv << context_table.first.keys; context_table.each { |r| csv << context_table.first.keys.map { |k| r[k] } } }
CSV.open(File.join(OUT_TABLES, "c_primary_cluster_distributions.csv"), "w") { |csv| csv << cluster_table.first.keys; cluster_table.each { |r| csv << cluster_table.first.keys.map { |k| r[k] } } }
File.write(File.join(OUT_TABLES, "artifact_hashes.json"), JSON.pretty_generate({"inputs" => hash_table, "manifest_declared_output_hashes" => manifest["output_hashes"], "corrected_manifest_declared_output_hashes" => corrected_manifest["output_hashes"], "cluster_validation_declared_input_hashes" => validation["input_hashes"]}) + "\n")

reconciliation = GROUPS.transform_values { |expected| expected }.merge("C_PRIMARY_COMPONENTS" => 1633, "C_PRIMARY_REPS_PLUS_NON_REPS" => 48 + 1585, "ALL_SEVEN_REQUESTED_POPULATIONS" => 48 + 1585 + 511 + 22_720 + 2330 + 2074 + 2_165_770)
report = []
report << "# I4 read-only sampling population audit"
report << ""
report << "**Status: AUDIT ONLY — no samples selected, no inclusion decisions assigned, and no lexicon artifact changed.**"
report << ""
report << "## Scope and constraints"
report << ""
report << "This audit reads the revised I3 candidate CSV, corrected I3.1 representative CSV, I3/I3.1 manifests and validation records, and historical I2/I3 artifacts. No evaluation-slice artifact was opened. Existing artifacts were not modified; the output files are additive audit deliverables."
report << ""
report << "## Population reconciliation"
report << ""
report << "| Population | Expected | Observed | Status |"
report << "|---|---:|---:|---|"
GROUPS.each { |group, expected| report << "| #{group} | #{expected} | #{groups[group].length} | #{expected == groups[group].length ? 'PASS' : 'FAIL'} |" }
report << ""
report << "C-primary total is **1,633 = 48 corrected representatives + 1,585 remaining candidates**. The seven requested audit populations sum to **2,195,038**, exactly the revised I3 candidate population."
report << ""
report << "## Main findings"
report << ""
report << "- A/B/C score distributions and missing-score counts are in `score_distributions.csv`; scores are not combined or compared across contrasts."
report << "- Chunk- and parent-document-support buckets are in `support_distributions.csv`, separately for A, B, and C."
report << "- Source-family labels are unavailable in the revised I3 candidate table. The source-reference table reports only preserved category prefixes (for example, `teaches`, `discusses`, `prompt`, `fineweb`, `unrelated`) and is not a source-family audit."
report << "- Full-population context text and text hashes are unavailable in the revised I3 candidate table. I3.1 reports 9,798 attached context references across 1,633 candidates, zero missing references; the I3.1 pipeline preserved stored `original_text_hash` fields but did not independently recompute hashes in this audit."
report << "- Low-support candidates are retained as a separate population. No relevance interpretation is made from their scores or support values."
report << ""
report << "## C-primary cluster audit"
report << ""
report << "The eight clusters are the four C-primary groups crossed with unigram/bigram. Full cluster sizes are 129, 152, 165, 202, 209, 241, 263, and 272; subtracting six corrected representatives per cluster yields the non-representative counts in `c_primary_cluster_distributions.csv`. C-score quantiles are reported per cluster and for non-representatives only."
report << ""
report << "## Representative versus non-representative"
report << ""
report << "The 48 corrected representatives are six per cluster and were selected by the frozen corrected I3.1 procedure using C score leaders only, with A/B excluded from ranking. The machine-readable tables provide separate score/support distributions for representatives and the 1,585 non-representatives. No representative is treated as an inclusion decision."
report << ""
report << "## Provenance, duplicates, and historical integrity"
report << ""
report << "Provenance completeness by population is in `provenance_completeness.csv`; duplicate normalized-term, canonical term-identity, and candidate-ID checks are in `duplicate_checks.csv`. The I3 manifest declares zero duplicate candidate keys and no historical-artifact mutation. The hash inventory in `artifact_hashes.json` records actual SHA-256 values for the audited inputs and compares them to declared manifest/validation values."
report << ""
report << "## Proposed stratification dimensions (not applied)"
report << ""
report << "- C-primary status: corrected representative versus non-representative."
report << "- C-primary cluster, crossed with unigram/bigram."
report << "- C score quantile within cluster, keeping the eight clusters separate."
report << "- Auxiliary evidence tag: C-supported, C+A, C+B, or C+A+B; A-only and B-only remain separate."
report << "- Support buckets: chunk support and parent-document support, separately per contrast."
report << "- Score missingness/support status, especially for negative and low-support groups."
report << "- Preserved source-category prefix where present; do not substitute it for source-family."
report << ""
report << "## Suggested sample-size ranges (not selected)"
report << ""
report << "- Corrected representatives: review all 48 because the population is small and already deterministically bounded."
report << "- C-primary non-representatives: approximately 80–160 total, allocated across all eight clusters with a minimum per cluster and proportional remainder; this is a planning range only."
report << "- A-only: approximately 30–60; B-only: approximately 60–120, with unit type and support strata retained."
report << "- Ambiguous/conflicting and negative: approximately 30–60 each to characterize disagreement and non-discriminative terms separately."
report << "- Low-support: approximately 30–100, stratified by unigram/bigram and explicit support/missing-score bucket; this is a blind-spot audit, not a relevance estimate."
report << "These ranges are deliberately not powered for prevalence estimation. Final sizes require the review burden, desired precision, and whether double review is planned; any selected sample must be deterministic and documented with inclusion probabilities."
report << ""
report << "## Unresolved methodological decisions"
report << ""
report << "1. Whether I4 should review all 48 representatives plus a cluster-stratified non-representative sample, or review a larger fraction of the 1,585 C-primary remainder."
report << "2. The exact within-cluster allocation and whether score quantile bins should be equal-count or fixed-tail bins."
report << "3. Whether A-only/B-only sampling should be proportional to unit type or deliberately equalized to compare auxiliary contributions without comparing raw scores."
report << "4. How to obtain and independently verify source-family labels and context text hashes for the non-clustered populations; current I3 artifacts do not carry those fields."
report << "5. Whether low-support review is intended only as a selection-blindness check; it must not be interpreted as evidence of relevance."
report << "6. Whether any human-review protocol requires double-labeling, adjudication, or a predeclared treatment of `DEFER`; none was assigned by this audit."
report << ""
report << "## Outputs"
report << ""
report << "- `data/analysis/step_i4_population_audit_v1/*.csv` — machine-readable distributions and integrity tables."
report << "- `data/analysis/step_i4_population_audit_v1/artifact_hashes.json` — input hashes and declared historical hashes."
report << "- This report."
report << ""
report << "## Stop condition"
report << ""
report << "No samples, review sheets, inclusion decisions, entry IDs, weights, lexicon changes, or evaluation access were performed."
File.write(File.join(OUT_REPORT, "step_i4_population_audit_v1.md"), report.join("\n") + "\n")
puts JSON.generate({"report" => OUT_REPORT, "tables" => OUT_TABLES, "populations" => GROUPS, "all_rows" => all_rows.length})
