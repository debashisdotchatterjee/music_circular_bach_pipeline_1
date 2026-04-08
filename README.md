# music_circular_bach_pipeline_1

The pipeline is built around official music21 functionality documented for this corpus and analysis workflow: the core corpus includes the Bach chorales (corpus.chorales). Iterator supports lazy iteration over them, note pitch classes are directly accessible, score.analyze('key') is supported for global key analysis, and analysis.floatingKey.KeyAnalyzer provides windowed local key paths via run(), configurable by windowSize.

The code computes the circular/toroidal quantities from the paper draft, automatically saves professional figures/tables/CSVs, prints tables inline, shows plots inline, and produces a final results zip when run in Colab. The latent-state section is coded honestly as an embedded toroidal approximation via Gaussian HMM, with a Gaussian Mixture fallback if needed. The .py file also passes a local syntax check.

*Colab run*:
!pip install -q -r requirements.txt
!python music_circular_bach_pipeline.py --max-chorales 120

*For the full Riemenschneider run*:
!pip install -q -r requirements.txt
!python music_circular_bach_pipeline.py --max-chorales 371

