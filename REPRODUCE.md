# Reproducing the experiments

Run from the repository root. Results are written to `runs/`.

Datasets: `highd_20m10s`, `ngsim_20m10s`, `mitra_t3`, `mitra_t4`, `mitra_t8`, `pems`.
Cases: `10` = 10 % probes, seed 0; `10s3` = seed 3; `loop4` = four loop detectors (NGSIM);
PeMS `4` = 4 masked stations, `4s2` = seed 2.

## Datasets

    python tools/highd_edie.py
    python tools/ngsim_edie.py
    python tools/mitra_edie.py
    python tools/mitra_probes.py
    python tools/pems_screen_days.py --raw-dir data/pems_raw/station_5min --meta data/pems_raw/station_metadata/d07_text_meta_2019_06_13.txt
    python tools/pems_measured.py

## PEGP

    python tools/refit_given.py --dataset highd_20m10s --given configs/pegp/highd_20m10s --out runs/sweep_highd_20m10s/pegp_final
    python tools/refit_given.py --dataset ngsim_20m10s --given configs/pegp/ngsim_20m10s --out runs/sweep_ngsim_20m10s/pegp_final
    python tools/refit_given.py --dataset mitra_t3 --given configs/pegp/mitra_t3 --out runs/sweep_mitra_t3/pegp_final
    python tools/refit_given.py --dataset mitra_t4 --given configs/pegp/mitra_t4 --out runs/sweep_mitra_t4/pegp_final
    python tools/refit_given.py --dataset mitra_t8 --given configs/pegp/mitra_t8 --out runs/sweep_mitra_t8/pegp_final
    python tools/refit_given.py --dataset pems --given configs/pegp/pems --out runs/sweep_pems/pegp_final

## Baselines

    python tools/run_highd_sweep.py run --dataset highd_20m10s --out runs/sweep_highd_20m10s --methods gprot,tfgan,asm
    python tools/run_baselines_converged.py --dataset highd_20m10s --methods pinn_lwr,pinn_arz,prgp_lwr,prgp_arz

PeMS and MiTra: `gprot` in the second command. NGSIM: `--extra-cases loop4`. PeMS: `--rates 4,7,9`. MiTra: `--rates 20,30,40,50`.

## HC-GP and null-space floors

    for ds in mitra_t3 mitra_t4 mitra_t8; do
      python tools/hcgp_nullspace.py sweep  --dataset $ds
      python tools/hcgp_nullspace.py floor --dataset $ds
      python tools/hcgp_lwr.py sweep  --dataset $ds
      python tools/hcgp_lwr.py floor --dataset $ds
    done
    python tools/mitra_compare.py --metric arz
    python tools/mitra_compare.py --metric lwr

    for ds in highd_20m10s ngsim_20m10s; do
      export HCGP_RATES=10,20,30,40,50 HCGP_ARZ_PARAMS=configs/hcgp_arz/$ds.json
      python tools/hcgp_nullspace.py sweep  --dataset $ds
      python tools/hcgp_nullspace.py floor --dataset $ds
      python tools/hcgp_lwr.py sweep  --dataset $ds
      python tools/hcgp_lwr.py floor --dataset $ds
    done
    unset HCGP_RATES HCGP_ARZ_PARAMS
    python tools/hcgp_main_compare.py

    export HCGP_ARZ_PARAMS=configs/hcgp_arz/ngsim_20m10s.json
    python tools/hcgp_loop.py arz
    python tools/hcgp_loop.py lwr
    unset HCGP_ARZ_PARAMS

    python tools/run_mitra_nullspace.py --stage synthetic
    python tools/run_mitra_nullspace.py --stage fixed
    python tools/run_mitra_nullspace.py --stage reference-sweep
    python tools/run_mitra_nullspace.py --stage tau
    python tools/mitra_nullspace_table.py

## Component diagnostics and uncertainty

    for ds in highd_20m10s ngsim_20m10s; do
      python tools/run_highd_sweep.py run --dataset $ds --out runs/sweep_$ds --methods diag_full_lwr,diag_full_arz
      python tools/summarize_kernel_diagnostics.py runs/sweep_$ds/kernel_diagnostics
    done
    python tools/pegp_uq.py --rates 10,20,40
    python tools/uq_metrics.py pegp
    python tools/uq_metrics.py table
    python tools/uq_metrics.py strata
    python tools/uq_arz_exact.py

TrafficFlowGAN:

    for r in 10 20 30 40 50; do for c in $r ${r}s1 ${r}s2 ${r}s3 ${r}s4; do
      python tools/tfgan_uq.py fit highd_20m10s $c
    done; done
    python tools/tfgan_uq.py score

## Tables and figures

    python tools/build_tables.py --dataset highd_20m10s
    python tools/build_tables.py --dataset ngsim_20m10s --extra-cases loop4
    python tools/build_tables.py --dataset pems --rates 4,7,9
    python tools/build_tables.py --dataset mitra_t3 --rates 20,30,40,50
    python tools/build_tables.py --dataset mitra_t4 --rates 20,30,40,50
    python tools/build_tables.py --dataset mitra_t8 --rates 20,30,40,50
    python tools/make_latex_tables.py --tables results/tables
    python tools/plot_recon_final.py --dataset ngsim_20m10s --case 10   # Figure 1
    python tools/plot_recon_final.py --dataset mitra_t4 --case 20       # Figure 2
