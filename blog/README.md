# Interactive technical article

This directory is a framework-free static article containing the final charts,
rollout browser, and Qwen token-level inspector.

Serve it from the repository root:

```bash
python -m http.server 4173 --directory blog
```

Then open <http://localhost:4173>.

The compact `data/results.json` bundle contains only the examples and aggregate
results used by the article. No API key, model download, or application server is
required to view it.
