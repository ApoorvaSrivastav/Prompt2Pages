"""Run the frozen-contract H4 prompt chunking stage."""

from prompt2pages.data.prompt_examples_h4 import run_h4


if __name__ == "__main__":
    result = run_h4()
    print({"status": result["status"], "chunking_run_id": result["chunking_run_id"], "chunk_count": result["counts"]["chunk_count"]})
