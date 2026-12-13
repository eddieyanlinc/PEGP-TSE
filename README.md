# PEGP: Physics-Embedded Gaussian Process for Traffic State Estimation

Code, configurations, results and Lean 4 proofs for the paper. Model: `tools/revision_pegp.py`.

    pip install -r requirements.txt
    bash tools/external/fetch_trafficflowgan.sh

| Dataset | Source | Location |
|---|---|---|
| HighD, recording 25 | https://www.highd-dataset.com | `data/raw/highd/25_tracks.csv` |
| NGSIM US-101 | https://data.transportation.gov | `data/ngsim_raw/Next_Generation_Simulation__NGSIM__Vehicle_Trajectories_and_Supporting_Data.csv` |
| MiTra, campaigns T3, T4, T8 | OPARA, doi:10.25532/OPARA-881 | `data/mitra_raw/Data_T*/T*_DAll.csv` |
| PeMS District 7 | https://pems.dot.ca.gov | `data/pems_raw/station_5min/d07_text_station_5min_2019_10_*.txt.gz` (Tue–Thu of Oct. 2019; the grid uses 2019_10_03), `data/pems_raw/station_metadata/d07_text_meta_2019_06_13.txt` |

Commands: `REPRODUCE.md`. Tests (after the datasets are built): `python -m unittest discover tests`. Results: `results/`. Proofs: `formal_verification/`.

MIT license (`LICENSE`).
