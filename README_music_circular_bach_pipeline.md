
# Circular / Toroidal Symbolic-Music Pipeline for Bach Chorales

This bundle contains a Colab-ready Python pipeline for the paper idea based on:

- **chromatic-circle encoding** of pitch class
- **circle-of-fifths encoding** of pitch class
- **duration-weighted circular summaries**
- **local tonal paths**
- **modulation-burden indices**
- **melody-line circular persistence**
- **comparison with `music21` global and floating key analysis**
- **embedded toroidal latent-regime approximation** via Gaussian HMM / Gaussian Mixture

## Files

- `music_circular_bach_pipeline.py` — main executable pipeline
- `requirements.txt` — core Python dependencies
- `README_music_circular_bach_pipeline.md` — this file

## Recommended usage in Google Colab

### Option A: upload the files manually
Upload the `.py`, `requirements.txt`, and `README` files to Colab, then run:

```python
!pip install -q -r requirements.txt
!python music_circular_bach_pipeline.py --max-chorales 120
```

### Option B: run the full corpus
The Riemenschneider numbering contains 371 chorales. For a fuller run:

```python
!pip install -q -r requirements.txt
!python music_circular_bach_pipeline.py --max-chorales 371 --note-window-size 32 --floating-key-window-measures 2 --max-hmm-states 5
```

## Main output structure

The script creates a folder such as:

```text
music_circular_bach_results/
    README_RESULTS.md
    figures/
    tables/
    data/
    logs/
```

and also creates:

```text
music_circular_bach_results.zip
```

## Important honesty note

The script implements the paper's exact circular summaries directly, but the hidden-state toroidal component is handled as a **computational approximation**:

- local circular features are computed honestly on the torus
- those features are embedded into Euclidean space
- a **Gaussian HMM** is fitted if `hmmlearn` is available
- otherwise a **Gaussian Mixture** fallback is used

So this is a **practical embedded toroidal regime model**, not an exact bivariate von Mises HMM.

## What the script computes

### Piece-level quantities

For each chorale, the script computes:

- weighted mean direction on the chromatic circle
- weighted mean direction on the circle of fifths
- resultant lengths `rho_phi`, `rho_psi`
- circular variances
- approximate von Mises concentration parameters
- approximate weighted Rayleigh references
- gamma index `rho_psi - rho_phi`
- local note-window modulation burden
- measure-window modulation burden from `music21.analysis.floatingKey`
- melody-line lag-1 circular persistence
- directional tonic estimate from the fifths-circle mean
- discrepancy against `music21` global key estimate

### Figures

The script generates publication-style PNG figures such as:

- corpus-wide rose plots
- note-count distribution
- `rho_phi` versus `rho_psi` scatter
- gamma-index distribution
- modulation-burden distribution
- melody-persistence distribution
- top stable pieces
- top modulating pieces
- representative-piece tonal path
- representative-piece latent-state timeline
- representative-piece transition heatmap

### Tables

The script saves CSV tables including:

- corpus overview
- piece-level summary
- top stable pieces
- top modulating pieces
- largest directional/global-key mismatches
- voice summary
- representative-piece state-model selection
- representative-piece state summary
- representative-piece transition matrix

## Tunable arguments

Useful command-line arguments:

```text
--max-chorales
--note-window-size
--floating-key-window-measures
--min-notes-per-piece
--max-hmm-states
--random-state
--results-root
--selected-piece-strategy
```

Example:

```python
!python music_circular_bach_pipeline.py     --max-chorales 200     --note-window-size 40     --floating-key-window-measures 2     --max-hmm-states 6     --selected-piece-strategy highest_modulation
```

## Suggested workflow for the paper

1. Run a pilot analysis with 50 to 120 chorales.
2. Inspect the inline tables and figures in Colab.
3. Run the full 371-chorale corpus.
4. Return the saved outputs for manuscript-ready Results/Discussion writing.
5. If needed, extend the script to:
   - major/minor subgroup comparison
   - voice-specific inferential sections
   - bootstrap uncertainty intervals
   - Bayesian hierarchical modeling
   - exact toroidal hidden-state likelihood work

## Notes for manuscript writing

A careful manuscript should describe the latent-state section as an **embedded toroidal approximation** unless an exact bivariate von Mises HMM likelihood is implemented and validated separately.

