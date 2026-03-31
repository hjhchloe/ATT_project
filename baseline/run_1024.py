from fixed_target_common import run_single_context_experiment

if __name__ == "__main__":
    run_single_context_experiment(
        text_file="2500_tokens.txt",
        context_len=1024,
        output_json="rusults_baseline/result_1024.json",
    )
    