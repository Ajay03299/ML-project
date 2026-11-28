# Madrid v2: final frozen efficiency evaluation

Base: `461d149f79fbbff34ee78bdf2397b93b2467b44e`, after the merged compact
Random Forest fix (PR #11). Branch: `bhavesh/final-efficiency`.
No model tuning is performed in this contribution.

The existing Madrid v2 shared cache is used with 60 sensors, an hourly grid,
a 60-minute horizon, 32 features, 200,000 training rows and seed 42.
The validation/test sets contain 106,160/105,765 usable rows. This repeats the
existing historical holdout; raw source preprocessing was not independently rebuilt.

The original complete benchmark process ended after saving 12 models. On
26 November it resumed the missing XGBoost and LightGBM fits after checking all
saved model hashes, estimator parameters, parameter-file hashes and matching
benchmark provenance. `resume_audit.json` records the verified checkpoints.
The complete default model list remained in force; no `--models` filter or
parameter tuning was used.

Run from the repository root using the package versions recorded in the manifests:

```sh
python -m experiments.bhavesh_final_benchmark --source madrid --n-sensors 60 --horizon-min 60 --max-train-rows 200000 --threads 2 --output-dir results/bhavesh/madrid_v2_h60_final
python -m experiments.analysis_c_efficiency --source madrid --n-sensors 60 --horizon-min 60 --max-train-rows 200000 --threads 2 --repeats 1 --reuse-benchmark-fit --latency-repeats 30 --output-dir results/bhavesh/madrid_v2_h60_final
python -m streamlit run app/streamlit_app.py
```

AdaBoost's original fit crossed a documented Windows idle-sleep/clock event.
The guarded same-setup timing audit uses this command after Analysis C:

```sh
python -m experiments.bhavesh_benchmark_timing_recheck --source madrid --n-sensors 60 --horizon-min 60 --max-train-rows 200000 --model AdaBoost --output-dir results/bhavesh/madrid_v2_h60_final
```

The original observations are retained in `*_before_timing_recheck.csv` and
the JSON audit. The repeat must reproduce the frozen validation score before
updating only timing-derived costs/plots. Test metrics and saved model files
are preserved. Temporary execution requests inhibit idle sleep during the
remaining measurement processes; no persistent power settings are changed.

The frozen benchmark deliberately omits `--models` and includes all 14 models.
Analysis C audits costs for every benchmark model; its default eight-model
scaling comparison uses five nested row counts with unchanged parameters.
Full-size fit times are reused from the controlled frozen benchmark; each is a
single observation. Smaller scaling samples are freshly fitted and scored only
on validation. Test labels are not used by the efficiency analysis.

Latency includes estimator validation and pandas slicing, but excludes feature
construction, cold model loading, networking and concurrency. File size is
uncompressed joblib storage, not peak RAM. These are local measurements, not
production service guarantees.

The historical `madrid_v2_h60_development` folder is preserved. The new evidence
belongs here. Large model files remain in ignored `models/`; videos and large
logs do not belong in this contribution.

## LaTeX

`report/bhavesh_final_report.tex` is the standalone report source.
`report/bhavesh_sections.tex` contains the same body for integration into the
team report. Keep `report/assets/` alongside the source when compiling.
The standalone preamble uses the original 10 pt Computer Modern typography,
small-cap section headings and black text/links. Compile with pdfLaTeX, or
`tectonic bhavesh_final_report.tex`, from the report directory.

The final artifact audit checks all 14 benchmark and efficiency rows, 40
scaling observations, frozen parameter hashes, saved models and the report PDF.
Streamlit AppTest selected every saved model and matched its forecast against
direct inference. The three browser screenshots show the forecast, the target-day
comparison and the benchmark table. The existing regression suite passed 46
tests. The PDF was compiled from the extracted LaTeX ZIP and all six pages were
visually checked.
