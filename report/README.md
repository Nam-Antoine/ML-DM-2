# Report (WP6, owner Nam)

The professor requires **LaTeX**. The report must be **at least 6 pages, with no source code**. The target is about 9 pages.

## Compile

- **Overleaf (recommended):** upload the `report/` folder and the `figures/` folder with the same layout as the repo (`report/` and `figures/` side by side), then set `report/main.tex` as the main document. Alternatively, sync the whole GitHub repo to Overleaf.
- **Locally:** `cd report && latexmk -pdf main` (or `pdflatex main`, `bibtex main`, then `pdflatex main` twice).

The report compiles before any result exists: missing figures show as a framed placeholder.

## Layout

The format follows the USTH DM&ML II reference report from a previous year: a title page (USTH logo, institution, members with student IDs, lecturer, date), an abstract page with a keyword table, a table of contents, a running header, numbered sections, references and appendices. The logo is in `report/figures/usth_logo.png`.

The body pages (sections 1–8) count toward the 6-page minimum. The title page, abstract, contents, references and appendices come on top.

| File | Section | Pages | Input | Task |
|---|---|---|---|---|
| `main.tex` | Title page: **fill in full names and student IDs** | — | team | T6.1 |
| `sections/00_abstract.tex` | Abstract + keywords (own page) | — | all briefs | T6.8 |
| `sections/01_introduction.tex` | 1. Introduction: problem statement and RQs, objectives, scope and assumptions | 0.75 | README §1 | T6.2 |
| `sections/02_background.tex` | 2. Background and related work | 1 | lectures, `docs/literature_notes.md` | T6.3 |
| `sections/03_data.tex` | 3. Data collection and dataset (+ data components table) | 0.5 | README §2, `docs/sections/01_data_audit.md` | T6.4 |
| `sections/04_methodology.tex` | 4. Methodology, preprocessing and feature engineering (+ KDD figure, course-mapping table, feature table) | 1.5 | `docs/sections/01_data_audit.md`, `03_features.md` | T6.4 |
| `sections/05_data_analysis.tex` | 5. Data analysis and pattern mining | 2 | `docs/sections/02_eda.md`, `04_pattern_mining.md`, T1.8 | T6.4 |
| `sections/06_experiments.tex` | 6. Experimental protocol and classification (+ classifier table, complexity table) | 1.5 | `docs/protocol.md`, `docs/sections/05_experiments.md` | T6.4 |
| `sections/07_discussion.tex` | 7. Interpretation of results and discussion (+ benchmark table, error-analysis table) | 1.5 | WP5, T3.9, T2.7, WP4 | T6.4 |
| `sections/08_conclusion.tex` | 8. Conclusion and future work (explicit answer to RQ1–RQ6, future-work table) | 0.5 | all | T6.4 |
| `sections/A_appendix.tex` | Appendices: project structure, pseudocode of the leakage experiment (pseudocode only, never code) | — | WP5 | T6.4 |
| `tables/course_mapping.tex` | README §3.2 | | | required |
| `tables/benchmark.tex` | README §7.2 | | T5.9 | required |
| `tables/complexity.tex` | README §7.3 | | T5.8, T3.6 | required |
| `references.bib` | README §13, style `unsrtnat` (numeric) | | | T6.6 |

## Conventions (T6.5)

- **Images only, no metadata (lecturer's rule, README §2.3 rule 0).** The report must show that every image is converted into a vector and that only the pixels and the class label are used. Never write that we used `leaf_id`, the leaf map, the provided split lists or file names. The split is "our image-based 80/20 split, with near-duplicate groups found from the pixels kept on one side". Leakage is "near-duplicate leakage".
- **Every number goes through `\res{value}{results/file.csv}`.** In draft mode the source file shows next to the number, so each owner can check their numbers (T6.7). Draft mode is now off (`\draftmodefalse` in `main.tex`) for the final PDF. Set `\draftmodetrue` to see the source files again.
- `\TBD{...}` marks a missing value and `\todo{...}` a writing note. Both are red in draft mode, and `\todo` disappears in the final PDF. Before submission, search for `TBD` and `todo`: none may remain.
- Figures: `\placeholderfig{figXY_name.png}{caption}{fig:label}` loads from `figures/` (300 dpi PNG made with `src/plotting.py`). Plan for 8 to 10 figures and about 5 tables.
- Refer with `\cref{...}`. Cite with `\citep{key}` or `\citet{key}`, using the keys in `references.bib`.
- Use the course notation and formulas (PCA steps, entropy and information gain, NMI, Davies–Bouldin, Dunn, precision and recall).
- **No source code** anywhere, not even in an appendix. Pseudocode is fine, as in the reference report. Describe parameters in words or tables.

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
