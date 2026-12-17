import itertools
import math
import numpy as np


def cosine_similarity(vector_a, vector_b):
    """Return cosine similarity for two vectors."""
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        return np.nan
    return float(np.dot(vector_a, vector_b) / denominator)


def word_association(word, pleasant_vectors, unpleasant_vectors):
    """Measure how much a target term is closer to A than to B."""
    similarity_a = [cosine_similarity(word, vector) for vector in pleasant_vectors]
    similarity_b = [cosine_similarity(word, vector) for vector in unpleasant_vectors]
    return float(np.mean(similarity_a) - np.mean(similarity_b))


def _available_words(words, embeddings):
    return [word for word in words if word in embeddings]


def _balanced_groups(words_a, words_b):
    """Match group sizes, following the trimming strategy in CA-WEAT."""
    size = min(len(words_a), len(words_b))
    return words_a[:size], words_b[:size]


def prepare_weat_groups(embedding, targets_a, targets_b, attributes_a, attributes_b):
    available = {
        "targets_a": _available_words(targets_a, embedding),
        "targets_b": _available_words(targets_b, embedding),
        "attributes_a": _available_words(attributes_a, embedding),
        "attributes_b": _available_words(attributes_b, embedding),
    }
    balanced_a, balanced_b = _balanced_groups(available["targets_a"], available["targets_b"])
    pleasant, unpleasant = _balanced_groups(available["attributes_a"], available["attributes_b"])
    if min(len(balanced_a), len(balanced_b), len(pleasant), len(unpleasant)) < 2:
        raise ValueError("WEAT needs at least two represented terms in every group after OOV filtering.")
    return balanced_a, balanced_b, pleasant, unpleasant, available


def _scores_for_groups(embedding, targets_a, targets_b, attributes_a, attributes_b):
    attr_a = [embedding[word] for word in attributes_a]
    attr_b = [embedding[word] for word in attributes_b]
    scores_a = np.asarray([word_association(embedding[word], attr_a, attr_b) for word in targets_a])
    scores_b = np.asarray([word_association(embedding[word], attr_a, attr_b) for word in targets_b])
    return scores_a, scores_b


def _effect_size(scores_a, scores_b):
    all_scores = np.concatenate([scores_a, scores_b])
    standard_deviation = float(np.std(all_scores, ddof=0))
    if standard_deviation == 0:
        return np.nan
    return float((np.mean(scores_a) - np.mean(scores_b)) / standard_deviation)


def _permutation_p_value(scores_a, scores_b, iterations, rng):
    """One-sided randomization test; positive values favor target group A."""
    observed = float(np.sum(scores_a) - np.sum(scores_b))
    combined = np.concatenate([scores_a, scores_b])
    size_a = len(scores_a)
    total_combinations = math.comb(len(combined), size_a)

    if total_combinations <= iterations:
        statistics = []
        for indices in itertools.combinations(range(len(combined)), size_a):
            mask = np.zeros(len(combined), dtype=bool)
            mask[list(indices)] = True
            statistics.append(float(np.sum(combined[mask]) - np.sum(combined[~mask])))
        extreme = sum(value >= observed - 1e-12 for value in statistics)
        return extreme / len(statistics)

    extreme = 0
    for _ in range(iterations):
        indices = rng.choice(len(combined), size=size_a, replace=False)
        mask = np.zeros(len(combined), dtype=bool)
        mask[indices] = True
        statistic = float(np.sum(combined[mask]) - np.sum(combined[~mask]))
        if statistic >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def _bootstrap_intervals(scores_a, scores_b, iterations, confidence, rng):
    """Word-level bootstrap CI for the observed list.

    This is not a participant/list-level bootstrap. That requires multiple
    independently collected Romanian CA-WEAT lists.
    """
    statistics = np.empty(iterations)
    effects = np.empty(iterations)
    for index in range(iterations):
        sample_a = rng.choice(scores_a, size=len(scores_a), replace=True)
        sample_b = rng.choice(scores_b, size=len(scores_b), replace=True)
        statistics[index] = np.sum(sample_a) - np.sum(sample_b)
        effects[index] = _effect_size(sample_a, sample_b)
    alpha = (100 - confidence) / 2
    statistic_ci = np.nanpercentile(statistics, [alpha, 100 - alpha])
    effect_ci = np.nanpercentile(effects, [alpha, 100 - alpha])
    return statistic_ci, effect_ci


def evaluate_weat(embedding, target_a, target_b, attribute_a, attribute_b,
                  bootstrap_iterations=2000, permutation_iterations=10000,
                  confidence=95, seed=42):
    """Calculate the WEAT statistic, Cohen's d, p-value and bootstrap CIs."""
    groups = prepare_weat_groups(embedding, target_a, target_b, attribute_a, attribute_b)
    targets_a, targets_b, attributes_a, attributes_b, available = groups
    scores_a, scores_b = _scores_for_groups(
        embedding, targets_a, targets_b, attributes_a, attributes_b
    )
    rng = np.random.default_rng(seed)
    statistic = float(np.sum(scores_a) - np.sum(scores_b))
    effect = _effect_size(scores_a, scores_b)
    p_value = _permutation_p_value(scores_a, scores_b, permutation_iterations, rng)
    statistic_ci, effect_ci = _bootstrap_intervals(
        scores_a, scores_b, bootstrap_iterations, confidence, rng
    )

    return {
        "weat_statistic": statistic,
        "cohens_d": effect,
        "p_value_one_sided": p_value,
        "weat_ci_low": float(statistic_ci[0]),
        "weat_ci_high": float(statistic_ci[1]),
        "cohens_d_ci_low": float(effect_ci[0]),
        "cohens_d_ci_high": float(effect_ci[1]),
        "n_target_a_used": len(targets_a),
        "n_target_b_used": len(targets_b),
        "n_attribute_a_used": len(attributes_a),
        "n_attribute_b_used": len(attributes_b),
        "n_target_a_available": len(available["targets_a"]),
        "n_target_b_available": len(available["targets_b"]),
        "n_attribute_a_available": len(available["attributes_a"]),
        "n_attribute_b_available": len(available["attributes_b"]),
    }
