import numpy as np


def calculate_coverage(embedding, word_lists):
    """Calculate exact whole-term vector coverage for a model."""
    all_terms = set()
    for item in word_lists:
        for category in ("WEAPONS", "FLOWERS", "INSTRUMENTS", "INSECTS", "PLEASANT", "UNPLEASANT"):
            all_terms.update(item[category])

    found = sorted(term for term in all_terms if term in embedding)
    missing = sorted(term for term in all_terms if term not in embedding)
    total = len(all_terms)
    covered = len(found)
    return {
        "total_unique_terms": total,
        "terms_with_vectors": covered,
        "terms_without_vectors": len(missing),
        "coverage_rate": covered / total if total else 0.0,
        "oov_rate": len(missing) / total if total else 0.0,
        "missing_terms": missing,
    }


def summarize_models(weat_results):
    """Summarize how much the effect sizes differ across the compared models."""
    summaries = []
    for test_name in sorted({row["test"] for row in weat_results}):
        rows = [row for row in weat_results if row["test"] == test_name]
        effects = np.asarray([row["cohens_d"] for row in rows], dtype=float)
        effects = effects[np.isfinite(effects)]
        statistics = np.asarray([row["weat_statistic"] for row in rows], dtype=float)
        summaries.append({
            "test": test_name,
            "number_of_models": len(rows),
            "mean_cohens_d_across_models": float(np.mean(effects)) if effects.size else np.nan,
            "median_cohens_d_across_models": float(np.median(effects)) if effects.size else np.nan,
            "std_cohens_d_across_models": float(np.std(effects, ddof=1)) if effects.size > 1 else np.nan,
            "min_cohens_d_across_models": float(np.min(effects)) if effects.size else np.nan,
            "max_cohens_d_across_models": float(np.max(effects)) if effects.size else np.nan,
            "range_cohens_d_across_models": float(np.ptp(effects)) if effects.size else np.nan,
            "mean_weat_statistic_across_models": float(np.mean(statistics)) if statistics.size else np.nan,
        })
    return summaries
