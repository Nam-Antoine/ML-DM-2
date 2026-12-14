# Report (WP6, owner Nam)

The professor requires **LaTeX**. The report must be **at least 6 pages, with no source code**. The target is about 9 pages.

## Compile

- **Overleaf (recommended):** upload the `report/` folder and the `figures/` folder with the same layout as the repo (`report/` and `figures/` side by side), then set `report/main.tex` as the main document. Alternatively, sync the whole GitHub repo to Overleaf.
- **Locally:** `cd report && latexmk -pdf main` (or `pdflatex main`, `bibtex main`, then `pdflatex main` twice).

The report compiles before any result exists: missing figures show as a framed placeholder.

## Layout

| File | Section | Pages | Input | Task |
|---|---|---|---|---|
| `sections/00_abstract.tex` | Abstract | 0.25 | all briefs | T6.8 |
| `sections/01_introduction.tex` | 1. Introduction | 0.75 | README §1 | T6.2 |
| `sections/02_background.tex` | 2. Background and related work | 1 | lectures, `docs/literature_notes.md` | T6.3 |
| `sections/03_process.tex` | 3. Project process (+ course-mapping table) | 1.5 | `docs/sections/01_data_audit.md`, `03_features.md` | T6.4 |
| `sections/04_data_analysis.tex` | 4. Data analysis | 2 | `docs/sections/02_eda.md`, `04_pattern_mining.md`, T1.8 | T6.4 |
| `sections/05_experiments.tex` | 5. Experiments (+ protocol, complexity table) | 1.5 | `docs/protocol.md`, `docs/sections/05_experiments.md` | T6.4 |
| `sections/06_evaluation.tex` | 6. Evaluation and discussion (+ benchmark table) | 1.5 | WP5, T3.9, T2.7, WP4 | T6.4 |
| `sections/07_conclusion.tex` | 7. Conclusion (explicit answer to RQ1–RQ6) | 0.25 | all | T6.4 |
| `tables/course_mapping.tex` | README §3.2 | | | required |
| `tables/benchmark.tex` | README §7.2 | | T5.9 | required |
| `tables/complexity.tex` | README §7.3 | | T5.8, T3.6 | required |
| `references.bib` | README §13, style `unsrtnat` (numeric) | | | T6.6 |

## Conventions (T6.5)

- **Every number goes through `\res{value}{results/file.csv}`.** In draft mode the source file shows next to the number, so each owner can check their numbers (T6.7). Set `\draftmodefalse` in `main.tex` for the final PDF.
- `\TBD{...}` marks a missing value and `\todo{...}` a writing note. Both are red in draft mode, and `\todo` disappears in the final PDF. Before submission, search for `TBD` and `todo`: none may remain.
- Figures: `\placeholderfig{figXY_name.png}{caption}{fig:label}` loads from `figures/` (300 dpi PNG made with `src/plotting.py`). Plan for 8 to 10 figures and about 5 tables.
- Refer with `\cref{...}`. Cite with `\citep{key}` or `\citet{key}`, using the keys in `references.bib`.
- Use the course notation and formulas (PCA steps, entropy and information gain, NMI, Davies–Bouldin, Dunn, precision and recall).
- **No source code** anywhere, not even in an appendix. Describe parameters in words or tables.

## Who sends what

Each WP owner writes a brief of at most 1 page in `docs/sections/`, using [`docs/sections/_TEMPLATE.md`](../docs/sections/_TEMPLATE.md). The report is written from these briefs, so they are mandatory and due by the results freeze (**Tue 22 Dec, 20:00**).

| Brief | Owner |
|---|---|
| `docs/sections/01_data_audit.md` | Antoine |
| `docs/sections/02_eda.md` | Greg |
| `docs/sections/03_features.md` | Minh |
| `docs/sections/04_pattern_mining.md` | Igor |
| `docs/sections/05_experiments.md` | Joseph |

## Review schedule (T6.7)

- **Wed 23 Dec:** report v1 sent to every owner.
- **Thu 24 Dec:** each owner checks their own section and numbers within 24 h. Report v2 follows.
- **Fri 25 Dec, 20:00:** final `report/report.pdf` (M4).
