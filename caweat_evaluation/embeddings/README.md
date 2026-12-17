# Embedding input format

Place one JSON file per model in this folder. The filename becomes the model name in the output tables.

Each file must map each complete Romanian list term to one numeric vector:

```json
{
  "trandafir": [0.12, 0.34, 0.56],
  "floare de colț": [0.21, 0.43, 0.65],
  "gândac": [0.32, 0.11, 0.78]
}
```

All vectors inside one model file must have the same dimension. Different models may have different dimensions.

Important requirements for the teammates exporting the files:
- Use the exact Romanian terms from `data/ro_lists.json` as keys (including diacritics).
- For multi-word expressions, export one vector for the complete expression. For static models, agree on a phrase-vector rule (for example, mean of known token vectors). For Transformer models, agree on a subtoken pooling rule (for example, mean of the last hidden-layer subtoken vectors).
- Do not silently replace missing words with zero vectors.
- If a Transformer can tokenize a word but cannot produce the agreed phrase vector, it should be listed as unavailable in the export notes. Tokenization coverage and whole-term vector coverage are different measures.
- Export vectors from a consistent layer/pooling choice for each model and document that choice in the report.

No example embedding files are included because fabricated vectors would produce meaningless research results.
