# Scripts for the QAA paper

"Parametric polynomials for amplitude amplification under noise: path interference and channel
identification" — C. Tosti, D. M. L. Mango, R. Cecere.

All scripts are in the same folder and import one another. Section, theorem and table numbers
refer to the submitted version of the paper. The reproduction script of the companion paper [1]
(Grover's algorithm, ideal case) is in its own repository: https://github.com/claudio-tosti/grover-parametric-polynomials,
archived on Zenodo, DOI: 10.5281/zenodo.25445850.

| Script | What it checks or produces |
|---|---|
| `noisy_polynomials.py` | Sects. 2–3 and 6–7: noisy polynomials derived from the circuit (Lemma 2.1, cumulative form (2.3), three-term recurrence (Prop. 2.5), quadratic invariant (Prop. 2.6), binomial form (Theorem 2.7), Table 1), dephasing R_k(b, q) (Lemma 2.3), identification in a_eff (Prop. 3.1), Theorem 4.1, Theorem 6.2, valuations (Prop. 6.1), stability (Table 6: maximum error over k = 0..k_opt against a reference in exact rational arithmetic, computed from the same double-precision input data). 24 checks, in exact arithmetic or numerical. |
| `verify_theorem_2_8.py` | Theorem 2.8: path expansion under a coherent phase error, over all paths for k ≤ 9; count C(i−1+d, d)·C(k−d, i) and comparison with the circuit recursion, in exact arithmetic. Standard library only. |
| `verify_theorem_2_9.py` | Theorem 2.9: interference between paths under dephasing, trajectory by trajectory and on average, in exact rational arithmetic (k ≤ 5 by default); counter-check with iteration 1 included in R(h); combined law for coherent error and dephasing (Sect. 2.4) in exact arithmetic over the Gaussian rationals. Standard library only. |
| `phase0_checks.py` | Sect. 4: criterion of Corollary 4.2, asymptotic behaviour and saturation (Sect. 4.3, Table 4), bound on P_max under dephasing (Sect. 4.2, fine grid 10⁻⁴ ≤ a ≤ 10⁻³, p ≤ 0.02), contributions by number of sojourns (Sect. 4.4), Appendix A; independent check of the dephasing damping law, formulated on paths between basis states. 9 checks. |
| `check_appendix_B4.py` | Appendix B.4: closed form of R_k and of the stationary point k* for dephasing and depolarization, inequality \|c\| < M, examples quoted in the text. Standard library only. |
| `rev4_numbers.py` | Values of Tables 4, 5 and 7 and of Appendix B (B.1–B.6), thresholds p_c of Proposition 3.3. |
| `diagnose_noise.py` | Sects. 9.1–9.4: profile recurrence in exact arithmetic (Theorem 9.1), full-register check, two-stage estimator, Monte Carlo of Sect. 9.3 (100 repetitions; S = 10³, 10⁴, 10⁵: the rows with S = 10⁴ correspond to Table 8), per-qubit dephasing (Sect. 9.4). Usage: `python diagnose_noise.py [exact\|full\|mc\|hw\|all]`. In `refine` the constraints of Sect. 9.5 apply ([0, π] × [0, ½]²). |
| `check_table8.py` | Quick check of the scenario of Table 8 (calibration a = 1/16, prediction for a = 1/1024) with 40 repetitions, about 1 minute. |
| `sim.py` | Gate-level density-matrix simulator of the circuit (n = 5), Sect. 9.5. |
| `test_sim.py` | Checks of the simulator (multi-controlled Z gates, ideal profile to within 10⁻¹²). |
| `validate_gate_level.py` | Data of Sect. 9.5 (S = 10⁴, K = 20, 100 repetitions, seed 2026), about 4 minutes. Writes `table9.json` (data of Figure 2) and `table10_results.json` (data of Figure 3: ideal formula, estimator, rescaled estimator, depolarization-only fit); the two file names date from an earlier numbering. |
| `baseline_comparison.py` | Comparison of the estimator with a depolarization-only fit and with stage 2 alone (Sects. 9.3 and 9.5). Usage: `python baseline_comparison.py mc` (scenario of Table 8) or `gate` (gate-level profiles). Also provides `fit_dep`, used by `validate_gate_level.py`. |
| `make_figs.py` | Figures 2 and 3 from the two JSON files (included in the package). |
| `table_gate_level_targets.py` | Sect. 9.5: case-by-case results of the gate-level prediction for the target instances {13} (Figure 3) and {2, 13, 27} (Table 9), read from `table10_results.json`, with the counts of item (iv); a case counts as correct if k_opt is right in at least 90% of the repetitions. Writes `table_gate_level_targets.csv`. |
| `circuits.py` | Figure 1 (`fig1_qaa_noisy.png`; also produces the ideal circuit figure of [1]). |
| `colab_run_all.py` | Runs the whole package in a single Colab cell and produces `reference_output_full.zip` (report, logs, environment, figures, regenerated JSON files and their comparison with the included ones). |
| `reference_output_full/` | Reference output of the full run on Colab (17 November 2026, Python 3.13.18, Linux x86-64, 30 minutes): `report.md` (no failed checks), the log of each script, `environment.json` with the SHA-256 checksums of the scripts, figures, regenerated JSON files and their comparison with the included ones (`json_compare.md`). |

## Usage

    pip install -r requirements.txt
    python noisy_polynomials.py
    python verify_theorem_2_8.py
    python verify_theorem_2_9.py
    python phase0_checks.py
    python check_appendix_B4.py
    python rev4_numbers.py
    python diagnose_noise.py all
    python check_table8.py
    python test_sim.py
    python validate_gate_level.py
    python baseline_comparison.py mc
    python baseline_comparison.py gate
    python make_figs.py
    python table_gate_level_targets.py
    python circuits.py

## Notes

- Tables 2, 3 and 10 of the paper are descriptive and are not produced by scripts.
- Table 6: the reference is in exact rational arithmetic (the double-precision input data are
  dyadic rationals), so the table is reproduced on any IEEE 754 machine.
- On Colab: paste `colab_run_all.py` into a cell and run it (about 20–40 minutes; `LONG = False`
  for the quick checks only).
  To use the repository on Colab, first clone it in a cell (`!git clone https://github.com/claudio-tosti/qaa-noisy-parametric-polynomials`), then
  paste `colab_run_all.py` into a new cell: the script finds the package by itself.
- `colab_run_all.py` writes its output to `reference_output_full/` in the current working
  directory, and `validate_gate_level.py` rewrites `table9.json` and `table10_results.json`.
  If you run them from inside the repository, the reference output and the included JSON files
  are overwritten; `git checkout -- .` restores them.
- `verify_theorem_2_9.py` takes the maximum value of k as an argument
  (`python verify_theorem_2_9.py 7`); the running time grows quickly with k.
- The figures use the Liberation Serif font; if it is not installed, matplotlib substitutes
  another one, with no effect on the data.

## How to cite

If you use this code, please cite the paper and the archived version of the code:

- Claudio Tosti, Dea Maria Luigia Mango, Raffaele Cecere, "Parametric polynomials for amplitude amplification under noise: path interference and channel identification", submitted to *Advances in Computational Science and Engineering*, 2026.
- Claudio Tosti, code for "Parametric polynomials for amplitude amplification under noise: path interference and channel identification", version 1.0.0, Zenodo, 2026. The DOI of the archived version is given in the paper and on the Zenodo record of this release (linked from the Releases page of this repository).

Citation metadata are also in `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`).

## Contact

Claudio Tosti (corresponding author), claudio.tosti@marconibari.edu.it
