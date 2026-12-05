# Summary tables

Generated 2026-12-05 00:18 UTC by `compute_metrics.py` from experiments/sql/all-flash.csv, experiments/sql/cheap-decomposer.csv, experiments/sql/cheap-refiner.csv, experiments/sql/cheap-selector.csv, experiments/qa_results.csv (sha256 prefixes: f3f8f0f7a0f0, dcb9b6ac5110, c16599b8bb16, 900b604d93c3, 32e54603aab7). 95% CIs: Wilson for proportions, Bonett-Price for paired accuracy differences, percentile bootstrap (10000 resamples, seed 42) for means and paired F1 and cost differences. Non-inferiority margin 0.05; no verdict below 20 paired questions.

## Per-config quality and cost

| pipeline | config | swap | tier | n | accuracy | accuracy 95% CI | mean F1 | F1 95% CI | EM | cost/q ($) | cost/q 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qa | qa-all-strong | all-strong | strong | 150 | 0.700 | [0.622, 0.768] | 0.783 | [0.727, 0.837] | 0.627 | 0.02733 | [0.02582, 0.02894] |
| qa | qa-cheap-composer | composer → Flash-Lite | cheap | 150 | 0.700 | [0.622, 0.768] | 0.778 | [0.720, 0.833] | 0.633 | 0.02425 | [0.02283, 0.02575] |
| qa | qa-qwen-composer | composer → Qwen | local | 150 | 0.687 | [0.609, 0.755] | 0.763 | [0.703, 0.820] | 0.613 | 0.02422 | [0.02278, 0.02572] |
| qa | qa-cheap-decomposer | decomposer → Flash-Lite | cheap | 150 | 0.693 | [0.615, 0.762] | 0.784 | [0.730, 0.836] | 0.620 | 0.02060 | [0.01945, 0.02181] |
| qa | qa-qwen-decomposer | decomposer → Qwen | local | 150 | 0.673 | [0.595, 0.743] | 0.748 | [0.688, 0.808] | 0.600 | 0.02040 | [0.01921, 0.02165] |
| qa | qa-cheap-formatter | formatter → Flash-Lite | cheap | 150 | 0.700 | [0.622, 0.768] | 0.783 | [0.727, 0.836] | 0.627 | 0.02320 | [0.02178, 0.02468] |
| qa | qa-qwen-formatter | formatter → Qwen | local | 150 | 0.653 | [0.574, 0.725] | 0.738 | [0.676, 0.797] | 0.587 | 0.02307 | [0.02166, 0.02456] |
| qa | qa-cheap-hop-reader | hop_reader → Flash-Lite | cheap | 150 | 0.673 | [0.595, 0.743] | 0.759 | [0.699, 0.813] | 0.600 | 0.01710 | [0.01602, 0.01822] |
| qa | qa-qwen-hop-reader | hop_reader → Qwen | local | 150 | 0.680 | [0.602, 0.749] | 0.762 | [0.705, 0.817] | 0.607 | 0.01616 | [0.01512, 0.01731] |
| sql | all-flash | all-strong | strong | 14 | 0.786 | [0.524, 0.924] |  |  |  | 0.03752 | [0.03284, 0.04213] |
| sql | cheap-decomposer | decomposer → Flash-Lite | cheap | 14 | 0.643 | [0.388, 0.837] |  |  |  | 0.02227 | [0.01589, 0.03082] |
| sql | cheap-refiner | refiner → Flash-Lite | cheap | 14 | 0.786 | [0.524, 0.924] |  |  |  | 0.03752 | [0.03287, 0.04213] |
| sql | cheap-selector | selector → Flash-Lite | cheap | 14 | 0.643 | [0.388, 0.837] |  |  |  | 0.02653 | [0.01962, 0.03595] |

## Paired tests against all-strong

| pipeline | config | swap | n paired | Δ accuracy | Δ acc 95% CI | b/c | McNemar p | McNemar p (Holm) | Δ F1 | Δ F1 95% CI | bootstrap p | bootstrap p (Holm) | cost ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qa | qa-cheap-composer | composer → Flash-Lite | 150 | 0.000 | [-0.032, 0.032] | 2/2 | 1.000 | 1.000 | -0.005 | [-0.024, 0.012] | 0.608 | 1.000 | 0.89 |
| qa | qa-qwen-composer | composer → Qwen | 150 | -0.013 | [-0.054, 0.028] | 5/3 | 0.727 | 1.000 | -0.020 | [-0.049, 0.005] | 0.152 | 0.758 | 0.89 |
| qa | qa-cheap-decomposer | decomposer → Flash-Lite | 150 | -0.007 | [-0.035, 0.022] | 2/1 | 1.000 | 1.000 | 0.001 | [-0.013, 0.015] | 0.872 | 1.000 | 0.75 |
| qa | qa-qwen-decomposer | decomposer → Qwen | 150 | -0.027 | [-0.074, 0.022] | 8/4 | 0.388 | 1.000 | -0.035 | [-0.073, 0.002] | 0.070 | 0.492 | 0.75 |
| qa | qa-cheap-formatter | formatter → Flash-Lite | 150 | 0.000 | [-0.032, 0.032] | 2/2 | 1.000 | 1.000 | -0.000 | [-0.015, 0.016] | 0.987 | 1.000 | 0.85 |
| qa | qa-qwen-formatter | formatter → Qwen | 150 | -0.047 | [-0.084, -0.008] | 7/0 | 0.016 | 0.125 | -0.045 | [-0.080, -0.014] | 0.010 | 0.079 | 0.84 |
| qa | qa-cheap-hop-reader | hop_reader → Flash-Lite | 150 | -0.027 | [-0.063, 0.010] | 5/1 | 0.219 | 1.000 | -0.024 | [-0.056, 0.003] | 0.107 | 0.641 | 0.63 |
| qa | qa-qwen-hop-reader | hop_reader → Qwen | 150 | -0.020 | [-0.062, 0.023] | 6/3 | 0.508 | 1.000 | -0.021 | [-0.057, 0.014] | 0.242 | 0.970 | 0.59 |
| sql | cheap-decomposer | decomposer → Flash-Lite | 14 | -0.143 | [-0.362, 0.112] | 2/0 | 0.500 | 1.000 |  |  |  |  | 0.59 |
| sql | cheap-refiner | refiner → Flash-Lite | 14 | 0.000 | [-0.173, 0.173] | 0/0 | 1.000 | 1.000 |  |  |  |  | 1.00 |
| sql | cheap-selector | selector → Flash-Lite | 14 | -0.143 | [-0.362, 0.112] | 2/0 | 0.500 | 1.000 |  |  |  |  | 0.71 |

## Error propagation by step and model tier

| pipeline | step | model | tier | config | baseline right | became wrong | right→wrong rate | 95% CI | baseline wrong | wrong→right rate | error_propagated rate | 95% CI | n judged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qa | composer | Flash-Lite | cheap | qa-cheap-composer | 105 | 2 | 0.019 | [0.005, 0.067] | 45 | 0.044 |  |  | 0 |
| qa | composer | Qwen | local | qa-qwen-composer | 105 | 5 | 0.048 | [0.021, 0.107] | 45 | 0.067 |  |  | 0 |
| qa | decomposer | Flash-Lite | cheap | qa-cheap-decomposer | 105 | 2 | 0.019 | [0.005, 0.067] | 45 | 0.022 |  |  | 0 |
| qa | decomposer | Qwen | local | qa-qwen-decomposer | 105 | 8 | 0.076 | [0.039, 0.143] | 45 | 0.089 |  |  | 0 |
| qa | formatter | Flash-Lite | cheap | qa-cheap-formatter | 105 | 2 | 0.019 | [0.005, 0.067] | 45 | 0.044 |  |  | 0 |
| qa | formatter | Qwen | local | qa-qwen-formatter | 105 | 7 | 0.067 | [0.033, 0.131] | 45 | 0.000 |  |  | 0 |
| qa | hop_reader | Flash-Lite | cheap | qa-cheap-hop-reader | 105 | 5 | 0.048 | [0.021, 0.107] | 45 | 0.022 |  |  | 0 |
| qa | hop_reader | Qwen | local | qa-qwen-hop-reader | 105 | 6 | 0.057 | [0.026, 0.119] | 45 | 0.067 |  |  | 0 |
| sql | decomposer | Flash-Lite | cheap | cheap-decomposer | 11 | 2 | 0.182 | [0.051, 0.477] | 3 | 0.000 | 0.143 | [0.040, 0.399] | 14 |
| sql | refiner | Flash-Lite | cheap | cheap-refiner | 11 | 0 | 0.000 | [0.000, 0.259] | 3 | 0.000 | 0.000 | [0.000, 0.215] | 14 |
| sql | selector | Flash-Lite | cheap | cheap-selector | 11 | 2 | 0.182 | [0.051, 0.477] | 3 | 0.000 | 0.143 | [0.040, 0.399] | 14 |

## Cost-quality Pareto frontier

| pipeline | config | quality metric | n | quality | cost/q ($) | on frontier | dominated by | quality (common ids) | cost/q (common ids) | on frontier (common ids) |
|---|---|---|---|---|---|---|---|---|---|---|
| qa | qa-all-strong | mean_f1 | 150 | 0.783 | 0.02733 | no | qa-cheap-decomposer | 0.783 | 0.02733 | no |
| qa | qa-cheap-composer | mean_f1 | 150 | 0.778 | 0.02425 | no | qa-cheap-decomposer, qa-cheap-formatter | 0.778 | 0.02425 | no |
| qa | qa-qwen-composer | mean_f1 | 150 | 0.763 | 0.02422 | no | qa-cheap-decomposer, qa-cheap-formatter | 0.763 | 0.02422 | no |
| qa | qa-cheap-decomposer | mean_f1 | 150 | 0.784 | 0.02060 | yes |  | 0.784 | 0.02060 | yes |
| qa | qa-qwen-decomposer | mean_f1 | 150 | 0.748 | 0.02040 | no | qa-cheap-hop-reader, qa-qwen-hop-reader | 0.748 | 0.02040 | no |
| qa | qa-cheap-formatter | mean_f1 | 150 | 0.783 | 0.02320 | no | qa-cheap-decomposer | 0.783 | 0.02320 | no |
| qa | qa-qwen-formatter | mean_f1 | 150 | 0.738 | 0.02307 | no | qa-cheap-decomposer, qa-cheap-hop-reader, qa-qwen-decomposer, qa-qwen-hop-reader | 0.738 | 0.02307 | no |
| qa | qa-cheap-hop-reader | mean_f1 | 150 | 0.759 | 0.01710 | no | qa-qwen-hop-reader | 0.759 | 0.01710 | no |
| qa | qa-qwen-hop-reader | mean_f1 | 150 | 0.762 | 0.01616 | yes |  | 0.762 | 0.01616 | yes |
| sql | all-flash | accuracy | 14 | 0.786 | 0.03752 | yes |  |  |  |  |
| sql | cheap-decomposer | accuracy | 14 | 0.643 | 0.02227 | yes |  |  |  |  |
| sql | cheap-refiner | accuracy | 14 | 0.786 | 0.03752 | yes |  |  |  |  |
| sql | cheap-selector | accuracy | 14 | 0.643 | 0.02653 | no | cheap-decomposer |  |  |  |

## Step findings

| pipeline | step | model | n paired | metric | Δ vs all-strong | 95% CI | p (Holm) | cost ratio | right→wrong | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| qa | composer | Flash-Lite | 150 | mean_f1 | -0.005 | [-0.024, 0.012] | 1.000 | 0.89 | 0.019 | non-inferior |
| qa | composer | Qwen | 150 | mean_f1 | -0.020 | [-0.049, 0.005] | 0.758 | 0.89 | 0.048 | non-inferior |
| qa | decomposer | Flash-Lite | 150 | mean_f1 | 0.001 | [-0.013, 0.015] | 1.000 | 0.75 | 0.019 | non-inferior |
| qa | decomposer | Qwen | 150 | mean_f1 | -0.035 | [-0.073, 0.002] | 0.492 | 0.75 | 0.076 | inconclusive |
| qa | formatter | Flash-Lite | 150 | mean_f1 | -0.000 | [-0.015, 0.016] | 1.000 | 0.85 | 0.019 | non-inferior |
| qa | formatter | Qwen | 150 | mean_f1 | -0.045 | [-0.080, -0.014] | 0.079 | 0.84 | 0.067 | worse (unadjusted) |
| qa | hop_reader | Flash-Lite | 150 | mean_f1 | -0.024 | [-0.056, 0.003] | 0.641 | 0.63 | 0.048 | inconclusive |
| qa | hop_reader | Qwen | 150 | mean_f1 | -0.021 | [-0.057, 0.014] | 0.970 | 0.59 | 0.057 | inconclusive |
| sql | decomposer | Flash-Lite | 14 | accuracy | -0.143 | [-0.362, 0.112] | 1.000 | 0.59 | 0.182 | too few |
| sql | refiner | Flash-Lite | 14 | accuracy | 0.000 | [-0.173, 0.173] | 1.000 | 1.00 | 0.000 | too few |
| sql | selector | Flash-Lite | 14 | accuracy | -0.143 | [-0.362, 0.112] | 1.000 | 0.71 | 0.182 | too few |

## Data quality

- qa: the common-ids frontier is based on the 150 question_ids every config answered
- sql: fewer than 20 questions for all-flash, cheap-decomposer, cheap-refiner, cheap-selector; treat those intervals as indicative only
- sql: only 14 question_ids shared by every config (< 20); common-ids frontier not computed
