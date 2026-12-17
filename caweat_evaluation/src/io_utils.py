import json
from pathlib import Path
import numpy as np


def load_word_lists(path):
    """Load CA-WEAT lists from the project's JSON format."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    lists = data.get("lists", [])
    if not lists:
        raise ValueError(f"No lists were found in {path}")

    required = {"WEAPONS", "FLOWERS", "INSTRUMENTS", "INSECTS", "PLEASANT", "UNPLEASANT"}
    for item in lists:
        missing = required - set(item)
        if missing:
            raise ValueError(f"List {item.get('id', '<unknown>')} is missing: {sorted(missing)}")
        for key in required:
            if not isinstance(item[key], list) or not item[key]:
                raise ValueError(f"List {item.get('id')} has an empty or invalid {key} list")
    return data


def load_embedding_file(path, lowercase=True):
    """Load a JSON mapping: {word: [embedding dimensions]}.

    Teammates should export one vector per complete list term, including
    multi-word expressions such as 'floare de colț'.
    """
    with open(path, "r", encoding="utf-8") as file:
        raw = json.load(file)

    embeddings = {}
    dimensions = None
    for word, vector in raw.items():
        key = str(word).strip()
        if lowercase:
            key = key.casefold()
        values = np.asarray(vector, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid vector for term {word!r} in {path}")
        if dimensions is None:
            dimensions = values.size
        elif values.size != dimensions:
            raise ValueError(f"Inconsistent vector dimensions in {path}: {word!r}")
        if np.linalg.norm(values) == 0:
            raise ValueError(f"Zero vector for term {word!r} in {path}")
        embeddings[key] = values

    if not embeddings:
        raise ValueError(f"No vectors found in {path}")
    return embeddings


def load_all_models(directory, lowercase=True):
    """Load every *.json embedding file in a directory."""
    directory = Path(directory)
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No model JSON files found in {directory}")
    return {
        path.stem: load_embedding_file(path, lowercase=lowercase)
        for path in files
    }
