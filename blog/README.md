# Minimal technical article

This directory contains a framework-free technical article. Its figures,
tables, and policy-history viewer use the included result bundle generated from
the real JSONL metrics, rollouts, and evaluations. Mathematical notation is
rendered with MathJax.

Serve it locally from the repository root:

```bash
python -m http.server 4173 --directory blog
```

Then open <http://localhost:4173>.

## Publishing

Everything under `blog/` is static, so it can be copied into a
`redundancylm/` directory in a GitHub Pages repository. Relative asset and data
paths are used throughout, making the page available at:

```text
https://mustafaah10.github.io/redundancylm/
```

No build framework, API key, model download, or Tinker access is required by
visitors. The committed `data/results.json` is the self-contained evidence
bundle used by the article.

The complete documents shown for the selected policy checkpoints come from
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
which is published under ODC-By. The article only embeds the small set of
examples selected for the policy-over-time viewer, not the full dataset.
