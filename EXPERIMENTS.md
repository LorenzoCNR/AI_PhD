# Experiment index and local results

Paths in code font are relative to the project root. Datasets, fit outputs, checkpoints, embeddings, numerical tables and PDF exports live in the local archive. Restore those artifacts at the listed paths before running a downstream stage. The Git repository contains code and references. The [data recovery guide](README.md#recovering-the-data) covers the original neural inputs. It does not retrieve the trained models or their outputs.

## Rats

The local `results/stime_condivise_1e_ext4_2d/thesis_completion/` directory contains the rat dataset and split tables and the recovered Position + Direction histories. Generate them in the cebra environment with `python -m codice.figura_2c_trial_safe.rat_thesis_recovery`. Its `REPORT.md` tracks unfinished factorial and gradient work. The separate `factorial_estimators.py` module contains preliminary fixed-pool estimator definitions.

The frozen Achilles gradient pilot runs with `python -m codice.figura_2c_trial_safe.rat_gradient_pilot` on CUDA, with one common TRAIN batch and 64 draws for each of three saved checkpoints. It writes diagnostics and checkpoint hashes to the local `results/stime_condivise_1e_ext4_2d/thesis_completion/gradient_pilot/` directory.

| Experiment | Code or protocol | Local results and provenance |
|---|---|---|
| Figure 1D and Extended Data 3 | [Rat recording and manifold runners](cebra_replica/README.md) | `results/risultati_finali_definitivi/INDICE.md` lists the full-recording figures for Achilles, Buddy, Cicero and Gatsby, including Soft Full and Reduced. |
| Figure 2B and 2C | [Figure 2B/2C reproduction guide](reproduction/figure2_bc/REPRODUCTION_REPORT.md) | `results/figura_2/fig2b/Achilles/` contains the Time/Hybrid comparison. The Full plot of the three Soft objectives is in `results/stime_condivise_1e_ext4_2d/full_definitiva/recording_figures/`. The 2C shuffle and trial-boundary comparisons are in `results/figura_2/storico_2026-10-28/2c/`. |
| Achilles sampling and target pilots | [Reduced sampler](codice/figura_2c_trial_safe/run_achilles_reduced_sampling.py), [Gaussian-logit variant](codice/figura_2c_trial_safe/run_achilles_gaussian_logits.py) | `results/parameter_optimization/sampling/achilles/reduced_delta10_delta20/` and `results/parameter_optimization/soft_time_gaussian_logits/achilles/seed_42/fold_0/`. The earlier export is at `results/EXPORT_LOSS_ANALYSIS/`. The comparison separates native sampled training curves from exact diagnostics on common batches. |
| Achilles temperature sensitivity | [Preflight runner](codice/figura_2c_trial_safe/temperature_preflight/run_preflight.py), [diagnostics](codice/figura_2c_trial_safe/temperature_preflight/analyze_preflight.py) | `results/parameter_optimization/temperature_preflight/MANIFEST.json` locates the 1.0, 0.5 and 0.25 runs and reference fits. The figure-ready subset and provenance are under `results/stime_condivise_1e_ext4_2d/full_definitiva/extended_data_2/`. |
| Figures 1E, 2D and Extended Data 4, final Full/Reduced campaign | [Full campaign](codice/figura_2c_trial_safe/full_definitiva/run_full_definitiva.py), [final evaluation](codice/figura_2c_trial_safe/full_definitiva/finalize_campaign.py), [Reduced sampling](codice/figura_2c_trial_safe/run_achilles_reduced_sampling.py) | `results/stime_condivise_1e_ext4_2d/full_definitiva/`. Start with `REPORT.md` and `CAMPAIGN_MANIFEST.json`, then use `DECODING_PROVENANCE.json` for source embeddings and `FIGURE_MANIFEST.json` for figures. Use `DECODING_PAIRED.csv`, `CONSISTENCY_INTER_PAIRED.csv`, `CONSISTENCY_INTRA_PAIRED.csv`, `EXACT_LOSS_PAIRED.csv` and `EFFICIENCY_PAIRED.csv` for the paired analyses. |
| TEST trajectories and persistence | [Frozen analysis commands and inputs](codice/figura_2c_trial_safe/RAT_FOLLOWUP.md) | `results/stime_condivise_1e_ext4_2d/full_definitiva/followup_rats/`. The `trajectories/` and `topology/` folders contain tables, figures and provenance. |

The 1D/EXT3 and 2B fits use the complete recording. In the quantitative campaign, 1E and EXT4 use TRAIN for consistency. Figure 2D measures TEST position error and balanced direction accuracy. The latter uses a TRAIN decoder with hyperparameters selected on VALID. Time and Hybrid have paired Full/Reduced results. Behavior Full has a separate historical provenance. The Reduced Time objective samples one temporal positive per anchor and uses a shared subset for the denominator.

With the existing Full and Reduced artifacts in place, run these modules from the project root in the `cebra` environment to regenerate the quantitative and presentation outputs.

```powershell
python -m codice.figura_2c_trial_safe.full_definitiva.finalize_campaign
python -m codice.figura_2c_trial_safe.full_definitiva.write_results_report
python -m codice.figura_2c_trial_safe.full_definitiva.consolidate_figures
```

For the temperature study, `python -m codice.figura_2c_trial_safe.temperature_preflight.analyze_preflight behavior` uses the historical Behavior runs and `python -m codice.figura_2c_trial_safe.temperature_preflight.finish_preflight` processes the archived temporal fits and regenerates the comparisons. The Full campaign's `preflight` and `campaign` subcommands run GPU smoke tests and training respectively. The temperature `run_preflight` module also trains missing fits.

## Monkey

The [Figure 3 and Extended Data 8 stage guide](cebra_replica/monkey/README.md) maps the original training and export stages. The latest frozen evaluation aligns CEBRA, Soft CNN and Soft Transformer on trial and time identifiers before fitting the downstream decoder. The default local output is `results/figura_3/verifica_e_tracce/`.

| Experiment | Archived inputs | Local outputs |
|---|---|---|
| 3H, common support | CEBRA under `results/monkey_figure3_paper_v1/` and the matching held-out Soft fit families `results/monkey_fig3h_soft_*_v1/` | `FIGURE_3H_MANIFEST.json`, `FIGURE_3H_MATCHED_SCORES.csv`, `FIGURE_3H_COMMON_SUPPORT.pdf`. |
| 3I, Behavior | The matching 3H position embeddings at 16D, seed 42 | `FIGURE_3I_MANIFEST.json`, `FIGURE_3I_POINTS.csv`, `FIGURE_3I_POSITION_XY_MATCHED.pdf`. |
| 3I, Time at 100 ms | `results/figura_3/b/stime/soft_time/`, including the frozen CEBRA and Soft Full/Reduced runs | `FIGURE_3I_TIME_100MS_MANIFEST.json`, `FIGURE_3I_TIME_100MS_POINTS.csv`, `FIGURE_3I_TIME_100MS_MATCHED.pdf`. |
| EXT8f, common support | `results/monkey_extended8_paper_v1/` and `results/monkey_ed8_soft_matched_v1/` | `EXT8F_MATCHED_MANIFEST.json`, `EXT8F_MATCHED_SCORES.csv`, `EXT8F_COMMON_SUPPORT.pdf`. |

The four-seed Full/Reduced Time comparison is in `results/figura_3/b/stime/soft_time/heldout_full_time_100ms_multiseed/`. Its training sources are [Full](codice/figura_2c_trial_safe/run_monkey_full_time_multiseed.py) and [Reduced](codice/figura_2c_trial_safe/run_monkey_time_multiseed.py).

Run the frozen evaluation in the `cebra` environment after restoring the archived inputs. Use the same `--output-dir` on all five commands if you want to keep a separate copy of the new figures and tables. The Time command loads an existing checkpoint and uses CUDA.

```powershell
python -m cebra_replica.monkey.monkey_inventory_ed8f
python -m cebra_replica.monkey.monkey_matched
python -m cebra_replica.monkey.monkey_ed8f_matched
python -m cebra_replica.monkey.monkey_time_trace
python -m cebra_replica.monkey.summarize_monkey
```

## UEA benchmarks

| Experiment | Code | Local results and provenance |
|---|---|---|
| Hard/Soft pilot on UWaveGestureLibrary and Heartbeat | [Pilot runner](user_soft/uea_cross_domain_pilot.py), [diagnostics and figures](user_soft/uea_cross_domain_figures.py) | `results/ai_time_series_benchmarks/uwave_heartbeat_pilot/`. The `EXPERIMENT_MANIFEST.json`, `SPLIT_MANIFEST.json` and `CHECKPOINT_INVENTORY.csv` identify the eight fit configurations, the splits and the frozen model files. |
| Official TEST on UWaveGestureLibrary and Heartbeat | [Frozen TEST evaluation](user_soft/uea_cross_domain_test.py), [TEST figures](user_soft/uea_cross_domain_test_figures.py) | `results/ai_time_series_benchmarks/uwave_heartbeat_pilot/official_test/`, with `TEST_PROTOCOL.json` and `TEST_RESULTS.csv`. The presentation index is one level up in `INDICE_PRESENTAZIONE.md`. |
| Preliminary NATOPS and PEMS-SF campaigns | [Benchmark runner](user_soft/uea_benchmark.py), [temperature review](user_soft/uea_temperature.py) | `results/ai_time_series_benchmarks/REPORT.md`, `completed_fit_manifest.json`, `temperature_validation/` and `pems_sf_diagnostics/REPORT.md`. |
| Screening of other UEA datasets | Local archive scripts `audit.py`, `audit_motion.py` and `audit_duckduckgeese.py` in the alternative datasets directory | `results/ai_time_series_benchmarks/alternative_datasets/ALTERNATIVE_DATASETS_AUDIT.md`, plus `motion_extension/ALTERNATIVE_DATASETS_AUDIT_MOTION.md` and `duckduckgeese/DUCKDUCKGEESE_AUDIT.md` in the same directory. |

The pilot expects the source ZIPs at `results/ai_time_series_benchmarks/alternative_datasets/sources/Heartbeat.zip` and `results/ai_time_series_benchmarks/alternative_datasets/motion_extension/sources/UWaveGestureLibrary.zip`. The TEST pass reads the frozen final and initialization checkpoints, then refits only the decoder with the configuration selected on VALID. Mean 16D is the main representation. Ordered 64D is the secondary representation.

To review the frozen fits or regenerate the official TEST outputs, use the existing `cebra` Python environment from the project root.

```powershell
python -m user_soft.uea_cross_domain_review --root results/ai_time_series_benchmarks/uwave_heartbeat_pilot
python -m user_soft.uea_cross_domain_test
```

## Final macaque campaign

The local output and scientific audit are in `results/figura_3/campagna_finale/REPORT_MACAQUE_FINAL.md`; `FIT_INVENTORY.csv` records the source manifests and frozen artifacts. This campaign added only the five missing seed-46 Time fits. The behavioral legacy window policy and the row-level ED8e shuffle must be reported with the comparisons; the report explains both. Large data, checkpoints and generated results remain local under the existing Git exclusions.

With the `cebra` environment activated, use `python -m user_soft.macaque_final_audit`, `python -m user_soft.macaque_final_consistency`, `python -m user_soft.macaque_final_diagnostics`, `python -m user_soft.macaque_final_timecourse`, `python -m user_soft.macaque_final_time_geometry`, `python -m user_soft.macaque_final_plots`, `python -m user_soft.macaque_final_visuals --no-animation`, `python -m user_soft.macaque_final_animation`, `python -m user_soft.macaque_final_more_plots`, and `python -m user_soft.macaque_final_report` to reconstruct derived outputs from the existing frozen inputs. The seed-46 fit runner is `python -m user_soft.macaque_final_seed46 --train`; do not launch it when only regenerating figures.
