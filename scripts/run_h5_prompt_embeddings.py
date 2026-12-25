"""Run the H5 E5-small-v2 embedding stage for H4 prompt chunks."""

from prompt2pages.data.prompt_examples_h5 import generate_prompt_embeddings


if __name__ == "__main__":
    result = generate_prompt_embeddings(
        chunks_path="data/processed/prompt_examples_h4/h4-prompt-chunks-v1/chunks.parquet",
        input_manifest_path="data/manifests/prompt-example-chunking/h4-prompt-chunks-v1.json",
        output_dir="data/processed/prompt_examples_h5/h5-e5-small-v2-v1",
        run_id="h5-e5-small-v2-v1",
        batch_size=256,
        device="mps",
    )
    print({"status": result["status"], "cache_hit": result.get("cache_hit", False), "outputs": result["outputs"]})
