# ENVISION 2K26 — PS06: Geomagnetic Storm Intelligence

Real-world, non-Kaggle, non-synthetic open-science datasets collected for Round 1 & Round 2.

## Files Included
- `geomagnetic_dst_clean.csv` — Cleaned WDC Kyoto hourly Dst index (2020-01-01 onwards, UTC). 49,143 Normal hours, 1,659 Storm hours (`dst_nt <= -50 nT`).
- `geomagnetic_dst_round1_features.csv` — Feature-engineered Dst table (`gap_hours`, `year`, `month`, `hour_utc`, `dst_change_1h`, `severity_band`).
- `storms_classified_1993_2025.csv` — Raw SuperMAG classified geomagnetic storms (1993–2025, `SMR <= -50 nT`).

## Data Provenance & Licenses
1. **WDC Kyoto Hourly Dst Index (Hugging Face)**
   - URL: https://huggingface.co/datasets/juliensimon/dst-index
   - Upstream: https://wdc.kugi.kyoto-u.ac.jp/dstdir/
   - License: CC-BY-NC-4.0
2. **SuperMAG Classified Geomagnetic Storms 1993–2025 (Zenodo / CERN)**
   - URL: https://zenodo.org/records/15127938
   - DOI: `10.5281/zenodo.15127938` (Paper DOI: `10.1029/2024GL110839`)
   - Upstream: https://supermag.jhuapl.edu (Johns Hopkins University APL)

## Honest Data Notes
- Real missing-time gap in 2025–2026 Dst readings is preserved (no synthetic imputation).
- Dst records combine `final`, `provisional`, and `realtime` quality flags.

