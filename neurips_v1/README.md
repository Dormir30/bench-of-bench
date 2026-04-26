# Bench-of-Benchmarks — NeurIPS 2026 E&D Track Submission Bundle

Anonymous submission to the NeurIPS 2026 Evaluations & Datasets Track.

## Contents

| File | Purpose |
|---|---|
| `main.tex` | Paper source (anonymous, 8 pp + refs + 3 appendices + checklist) |
| `main.pdf` | Compiled paper (16 pp total) |
| `references.bib` | BibTeX bibliography (17 entries) |
| `checklist.tex` | NeurIPS 2026 Paper Checklist (16 questions, all answered) |
| `neurips_2026.sty` | Official NeurIPS 2026 LaTeX style with `[eandd]` track option |
| `figures/` | All embedded figures (PNG, 300 dpi) |
| `croissant.json` | Croissant 1.1 metadata for the released benchmarks (TODO when uploading dataset) |

## How to compile

```
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Submission notes

- **Track**: Evaluations & Datasets (E&D)
- **Page count**: 8 pp main paper + references on p.8/9 + appendices A/B/C on p.9 + checklist on pp.10-16. Within E&D Track 9-page limit.
- **Anonymity**: Author block uses placeholder; the abstract URL is a placeholder (`bench-of-bench-XXXX`) until the anonymous.4open.science repo is created.
- **OpenReview Primary Area**: Datasets and benchmarks; Evaluation methodology
- **OpenReview Contribution Type**: Benchmark (+ Evaluation methodology if multi-select)

## Pre-submission checklist

- [x] Anonymized author block
- [x] Compiled with `[eandd]` track option
- [x] All 16 NeurIPS Paper Checklist items answered with citations to paper sections
- [x] Limitations explicit (§7) and pre-registered replication design (§9)
- [x] Appendices: Proof Sketches (A), Croissant schema (B), Datasheet (C)
- [ ] Anonymous repo URL inserted in Abstract footnote (replace `bench-of-bench-XXXX`)
- [ ] Final compile + pdf size sanity-check
