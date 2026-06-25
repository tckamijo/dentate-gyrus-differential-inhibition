# NOTICE — code correction (2026-06-25)

A short-term-plasticity (Tsodyks–Markram) **facilitation bug** was identified and fixed
in two analysis scripts of this repository:

- `code/experiments/bayesian_pattern_separation.py`
- `code/visualization/create_figure5.py`

The buggy line `u = u - u` reset the facilitation variable to zero at every spike,
preventing facilitation from accumulating across a spike train. It has been replaced
with the standard facilitating update `u = u + U*(1 - u)` (with between-spike decay
toward `U`), matching the Tsodyks–Markram implementation used elsewhere in this
project and in the companion three-pathway model.

**Impact.** The affected proximal-pathway components are depression-dominant
(`tau_rec >> tau_facil`), so the quantitative effect of the correction is small
(a few percent; mild facilitation appears only at the highest frequencies). The
differential-inhibition pattern-separation effect is robust to this correction and
to the choice of proximal-pathway parameters.

A reproducibility-first reanalysis (fixed seeds, event-based integration, guarded
pattern-separation metric) is in preparation and supersedes the exploratory
analyses in this repository.
