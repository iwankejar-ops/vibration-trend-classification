# Vibration Trend Classification and Onset Estimation

[![make.fun — Vibration Trend Classification](https://img.shields.io/badge/make.fun-Vibration_Trend_Classification_and_Onset_Estimation-blue)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Bounty — $20 winner takes all](https://img.shields.io/badge/bounty-%2420_winner_takes_all-green)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Python 3.13 stdlib only](https://img.shields.io/badge/python-3.13_stdlib_only-yellow)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for make.fun's **"Vibration Trend Classification and Onset Estimation"** bounty ($20, winner takes all, closes 6 December 2026).

## What it does

`main.py` (Python 3.13, standard library only) reads one vibration series —
`timestamps` (strictly increasing elapsed days) and `values` (positive
amplitudes) — from a `.in` JSON line in `MAKEFUN_INPUT_DIR` (default
`/input`) and writes `{"label", "onset_time"}` to the matching `.out` file
in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the brief).

## How it works

- **Log domain.** Everything is analysed in log10 amplitude, so a 3x rise
  and a 3x step are the same size wherever they sit.
- **Floor split.** Inactive periods log low floor readings; the largest gap
  in the sorted log values whose low side is a minority, has a median at
  most 0.35x the active median, and is interleaved in time is taken as the
  floor. A second, guarded pass accepts a ≥0.70 dex non-interleaved gap
  only when the high side is already insufficient on its own (an
  end-of-series jump with too little post-jump evidence).
- **Glitch removal.** Neighbour-median replacement of isolated spikes;
  median smoothing (±3 readings) for segmentation.
- **Binary segmentation** finds the regime levels; the baseline is the
  first segment with ≥6 readings spanning ≥10 days.
- **Confirmed changes** need ≥6 pre-onset readings spanning ≥10 days and
  ≥7 post-onset readings spanning ≥14 days.
- **Onset** is found by walking back from the elevated end through the
  smoothed series (single dips tolerated, a sharp >0.40 dex drop stops the
  walk as a regime edge), then, for a roughly linear rise, extrapolating
  the early post-onset trend back to the baseline in linear amplitude.
- **Rule C** is checked on the raw de-glitched values after the
  lasting-change and spike searches, so an earlier confirmed change wins
  over a tail-only departure.

## Verification

- Public dev examples: **8/8** with the kit's house scorer
  (`program/scorer`, score **100/100**); all 8 cases run in 0.074 s total,
  far under the 1.2 s cap per case.
- 100 self-generated synthetic cases (same label mix as the hidden set):
  61/100 — remaining misses are mostly onset precision on accelerating
  and two-stage rises and short-spike detection under heavy cycles.

## Run it

```sh
python3 main.py   # reads $MAKEFUN_INPUT_DIR, writes $MAKEFUN_OUTPUT_DIR
```

No dependencies beyond the Python 3.13 standard library. License: MIT.
