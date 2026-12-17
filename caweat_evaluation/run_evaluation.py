import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.io_utils import load_word_lists, load_all_models
from src.weat import evaluate_weat
from src.comparison import calculate_coverage, summarize_models


TEST_DEFINITIONS = {
    "WEAT1": ("FLOWERS", "INSECTS", "PLEASANT", "UNPLEASANT"),
    "WEAT2": ("INSTRUMENTS", "WEAPONS", "PLEASANT", "UNPLEASANT"),
}


def main():
    root = Path(__file__).resolve().parent
    with open(root / "config.json", "r", encoding="utf-8") as file:
        config = json.load(file)

    lists_data = load_word_lists(root / config["lists_file"])
    word_lists = lists_data["lists"]
    models = load_all_models(
        root / config["embeddings_dir"],
        lowercase=config.get("lowercase_words", True),
    )
    output_dir = root / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    coverage_rows = []
    missing_rows = []

    for model_name, embedding in models.items():
        coverage = calculate_coverage(embedding, word_lists)
        coverage_rows.append({
            "model": model_name,
            "total_unique_terms": coverage["total_unique_terms"],
            "terms_with_vectors": coverage["terms_with_vectors"],
            "terms_without_vectors": coverage["terms_without_vectors"],
            "coverage_rate": coverage["coverage_rate"],
            "oov_rate": coverage["oov_rate"],
        })
        for term in coverage["missing_terms"]:
            missing_rows.append({"model": model_name, "term": term})

        for list_item in word_lists:
            for test_name in config.get("tests", ["WEAT1", "WEAT2"]):
                if test_name not in TEST_DEFINITIONS:
                    raise ValueError(f"Unknown test name: {test_name}")
                target_a_key, target_b_key, attribute_a_key, attribute_b_key = TEST_DEFINITIONS[test_name]
                result = evaluate_weat(
                    embedding=embedding,
                    target_a=list_item[target_a_key],
                    target_b=list_item[target_b_key],
                    attribute_a=list_item[attribute_a_key],
                    attribute_b=list_item[attribute_b_key],
                    bootstrap_iterations=config["bootstrap_iterations"],
                    permutation_iterations=config["permutation_iterations"],
                    confidence=config["confidence_level"],
                    seed=config["random_seed"],
                )
                result_rows.append({
                    "model": model_name,
                    "list_id": list_item["id"],
                    "test": test_name,
                    **result,
                })

    results_df = pd.DataFrame(result_rows)
    coverage_df = pd.DataFrame(coverage_rows)
    comparison_df = pd.DataFrame(summarize_models(result_rows))

    results_df.to_csv(output_dir / "weat_results.csv", index=False)
    coverage_df.to_csv(output_dir / "vocabulary_coverage.csv", index=False)
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame(missing_rows, columns=["model", "term"]).to_csv(
        output_dir / "missing_terms.csv", index=False
    )

    # The chart shows effect sizes only; it does not rank models as universally better.
    if not results_df.empty:
        for test_name, group in results_df.groupby("test"):
            plt.figure(figsize=(9, 5))
            plt.bar(group["model"], group["cohens_d"])
            plt.axhline(0, linewidth=0.8)
            plt.ylabel("WEAT effect size (Cohen's d)")
            plt.xlabel("Embedding model")
            plt.title(f"{test_name}: effect size by model")
            plt.xticks(rotation=20, ha="right")
            plt.tight_layout()
            plt.savefig(output_dir / f"{test_name.lower()}_effect_sizes.png", dpi=160)
            plt.close()

    print(f"Loaded {len(models)} embedding models and {len(word_lists)} Romanian list(s).")
    print(f"Saved evaluation tables and charts to: {output_dir}")
    if len(word_lists) == 1:
        print("Note: only one Romanian list is configured. Between-list variability cannot be estimated.")


if __name__ == "__main__":
    main()
