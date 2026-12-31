#!/usr/bin/env ruby
# Read-only K1 evidence collector. It never writes to the repository.
require "digest"
require "fileutils"
require "json"
require "pathname"
require "set"
require "uri"

ROOT = Pathname.new(Dir.pwd)
EVAL_MANIFEST = ROOT / "data/manifests/fineweb-eval-50k-a3-20261222T165502Z.json"
SEED_MANIFEST = ROOT / "data/manifests/fineweb-seed-5k-a2-fineweb-seed-5k-20261222T121509Z.json"

def sha256(path)
  d = Digest::SHA256.new
  File.open(path, "rb") { |f| while (buf = f.read(1_048_576)); d.update(buf); end }
  d.hexdigest
end

def stable_document_id(source, config, source_id, text)
  identity = source_id.nil? || source_id == "" ? ["text", Digest::SHA256.hexdigest(text)] : ["source-id", source_id.to_s]
  Digest::SHA256.hexdigest(JSON.generate([source, config, identity]))
end

def git_index_paths
  path = ROOT / ".git/index"
  return Set.new unless path.file?
  data = path.binread
  return Set.new unless data.byteslice(0, 4) == "DIRC"
  version = data.byteslice(4, 4).unpack1("N")
  count = data.byteslice(8, 4).unpack1("N")
  return Set.new unless [2, 3].include?(version)
  offset = 12
  paths = Set.new
  count.times do
    entry_start = offset
    offset += 40
    offset += 20
    flags = data.byteslice(offset, 2).unpack1("n")
    offset += 2
    nul = data.index("\0", offset)
    paths.add(data.byteslice(offset, nul - offset).force_encoding("UTF-8"))
    offset = nul + 1
    offset += 1 while (offset - entry_start) % 8 != 0
    # Extended entries carry an additional two-byte flags field.
    if (flags & 0x4000) != 0
      offset += 2
    end
  end
  paths
rescue StandardError
  Set.new
end

def manifest_paths(manifest)
  paths = [EVAL_MANIFEST, SEED_MANIFEST, ROOT / "configs/fineweb-partition-v1.yaml"]
  [manifest, JSON.parse(SEED_MANIFEST.read)].each do |m|
    paths << ROOT / m["outputs"]["documents"] if m["outputs"] && m["outputs"]["documents"]
    paths << ROOT / m["outputs"]["source_records"] if m["outputs"] && m["outputs"]["source_records"]
    (m["batches"] || []).each do |b|
      paths << ROOT / b["outputs"]["documents"]
      paths << ROOT / b["outputs"]["raw_source_records"]
      paths << (ROOT / b["outputs"]["documents"]).dirname / "batch.json"
    end
  end
  paths.select(&:file?).uniq
end

def read_raw(path, source, config, revision, namespace, expected_partition)
  ids = []; hashes = []; urls = []; domains = []; missing = Hash.new(0); malformed = 0; computed_mismatches = 0
  partition_mismatch = 0; lines = 0
  File.foreach(path, encoding: "UTF-8") do |line|
    lines += 1
    begin
      r = JSON.parse(line)
      text = r["text"]
      id = r["id"]
      malformed += 1 unless r.is_a?(Hash) && text.is_a?(String)
      missing["text"] += 1 unless text.is_a?(String) && !text.empty?
      missing["id"] += 1 if id.nil? || id == ""
      missing["url"] += 1 unless r["url"].is_a?(String) && !r["url"].empty?
      missing["domain"] += 1 unless r["url"].is_a?(String) && (URI.parse(r["url"]).host rescue nil)
      next unless text.is_a?(String)
      h = Digest::SHA256.hexdigest(text)
      did = stable_document_id(source, config, id, text)
      ids << did; hashes << h
      u = r["url"].to_s; urls << u unless u.empty?
      domains << (URI.parse(u).host rescue nil) unless u.empty?
      if expected_partition
        digest = Digest::SHA256.digest(namespace + "\0" + did).unpack1("H*").to_i(16)
        actual = digest < ((1 << 256) / 5) ? "seed" : "evaluation"
        partition_mismatch += 1 unless actual == expected_partition
      end
    rescue JSON::ParserError
      malformed += 1
    end
  end
  count = ->(values) { values.each_with_object(Hash.new(0)) { |v,h| h[v] += 1 }.select { |_,v| v > 1 } }
  {"lines"=>lines, "ids"=>ids, "hashes"=>hashes, "urls"=>urls, "domains"=>domains,
   "missing"=>missing, "malformed"=>malformed, "partition_mismatch"=>partition_mismatch,
   "duplicate_ids"=>count.call(ids), "duplicate_hashes"=>count.call(hashes),
   "duplicate_urls"=>count.call(urls)}
end

eval_manifest = JSON.parse(EVAL_MANIFEST.read)
seed_manifest = JSON.parse(SEED_MANIFEST.read)
eval_raw = ROOT / eval_manifest["outputs"]["source_records"]
seed_raw = ROOT / seed_manifest["outputs"]["source_records"]
eval_stats = read_raw(eval_raw, "HuggingFaceFW/fineweb", "sample-10BT", eval_manifest["dataset_revision"], eval_manifest["split"]["namespace"], "evaluation")
seed_stats = read_raw(seed_raw, "HuggingFaceFW/fineweb", "sample-10BT", seed_manifest["dataset_revision"], seed_manifest["split"]["namespace"], "seed")

def manifest_hash_check(manifest)
  checks = []
  (manifest["batches"] || []).each do |b|
    ["documents", "raw_source_records"].each do |key|
      path_key = key == "documents" ? "documents" : "raw_source_records"
      path = ROOT / b["outputs"][path_key]
      expected = b.dig("sha256", key)
      checks << {"path"=>path.relative_path_from(ROOT).to_s, "exists"=>path.file?,
                 "size_match"=>(b.dig("file_sizes_bytes", key).nil? || (path.file? && path.size == b.dig("file_sizes_bytes", key))),
                 "hash_match"=>(path.file? && sha256(path) == expected)}
    end
  end
  ["documents", "source_records"].map do |key|
    path = ROOT / manifest["outputs"][key]
    expected = manifest.dig("artifact_sha256", key)
    {"path"=>path.relative_path_from(ROOT).to_s, "exists"=>path.file?,
     "hash_match"=>(path.file? && sha256(path) == expected)}
  end + checks
end

eval_hash_checks = manifest_hash_check(eval_manifest)
seed_hash_checks = manifest_hash_check(seed_manifest)
hash_check_summary = ->(checks) { {"files"=>checks.length, "missing"=>checks.count { |x| !x["exists"] }, "size_mismatches"=>checks.count { |x| x.key?("size_match") && !x["size_match"] }, "hash_mismatches"=>checks.count { |x| !x["hash_match"] }} }

inventory = manifest_paths(eval_manifest).map do |p|
  rel = p.relative_path_from(ROOT).to_s
  {"path"=>rel, "type"=>p.extname.empty? ? "file" : p.extname[1..], "bytes"=>p.size, "sha256"=>sha256(p), "tracked"=>git_index_paths.include?(rel)}
end

evidence = {
  "manifest_sha256"=>sha256(EVAL_MANIFEST),
  "seed_manifest_sha256"=>sha256(SEED_MANIFEST),
  "inventory"=>inventory,
  "eval_raw"=>eval_stats.reject { |k,_| ["ids","hashes","urls","domains"].include?(k) },
  "seed_raw"=>seed_stats.reject { |k,_| ["ids","hashes","urls","domains"].include?(k) },
  "cross_partition"=>{
    "shared_document_ids"=>(eval_stats["ids"] & seed_stats["ids"]).length,
    "shared_text_hashes"=>(eval_stats["hashes"] & seed_stats["hashes"]).length,
    "shared_urls"=>(eval_stats["urls"] & seed_stats["urls"]).length
  },
  "index_parser_tracked_count"=>git_index_paths.length,
  "manifest_hash_checks"=>{"eval"=>hash_check_summary.call(eval_hash_checks), "seed"=>hash_check_summary.call(seed_hash_checks)},
  "manifest_hash_check_details"=>{"eval"=>eval_hash_checks, "seed"=>seed_hash_checks}
}
rendered = JSON.pretty_generate(evidence) + "\n"
out = ROOT / "reports/step_k1_a3_population_audit_v1"
FileUtils.mkdir_p(out)
(out / "k1_evidence.json").write(rendered)
puts rendered
