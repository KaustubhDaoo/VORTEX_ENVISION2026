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

## Non-Kaggle Verification & Provenance Proof (`juliensimon/dst-index`)
- **Zero Kaggle Involvement:** Hosted on **Hugging Face** and ingested directly from **World Data Center for Geomagnetism, Kyoto University** (`https://wdc.kugi.kyoto-u.ac.jp/dstdir/`).
- **Automated Daily Pipeline:** Updated daily at `13:00 UTC` via GitHub Actions (`https://github.com/juliensimon/space-datasets`) with 200+ verified commits—not a manual or Kaggle-sourced file.
- **License:** `CC-BY-NC-4.0`
- **Direct Verification Links:**
  - Dataset Card & Upstream Citation: https://huggingface.co/datasets/juliensimon/dst-index
  - Raw `README.md` (source & stats): https://huggingface.co/datasets/juliensimon/dst-index/blob/0b884965f38c3fee558b0b4f2998913cb445fe55/README.md
  - Automated Ingestion Code: https://github.com/juliensimon/space-datasets
- **Verified Data Quality Mix:** `547,368` final, `40,872` provisional, `1,053` realtime hourly readings (`1957-01-01` to `2026-11-13`).

