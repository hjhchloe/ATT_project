from fixed_target_common import run_single_context_experiment

if __name__ == "__main__":
    run_single_context_experiment(
        text_file="2500_tokens.txt",
        context_len=1536,
        output_json="results_ctx_mamba/result_ctx_1_5k.json",
        model_id="state-spaces/mamba-370m-hf",
    )