# Behavior-Equivalent Inversion of Routing Mechanisms from Constrained Observations

Code and data accompanying the manuscript *Behavior-equivalent inversion of routing
mechanisms from constrained observations: decision-consistent symbolic regression and
an emulator*.

The repository contains the routing abstraction, the decision-consistent fitness and its
constraint terms, the template-seeded genetic program with constant refinement, the
selection-rule distillation and exception-learning routines, the propagation-mechanism and
timer estimators, the event-driven emulator, and the scripts that regenerate every table
and figure reported in Section VI of the paper.

A Chinese description of the same material is in `README_zh.md`.

The repository also hosts `paper3_twin_fuzzing/`, an independent study of a calibrated
multi-source digital twin for mechanism-level routing faults; see its own README.

## Layout

```
src/                     library code
  data.py                GraphML loading, feature synthesis, metric families, observation sampling
  routing.py             all-pairs shortest paths, consistency test, validity sets
  gp.py                  expression trees, mutation/crossover, template seeds, constant refinement, GP loop
  inversion.py           RoutingProblem (fitness, constraints, template library), linear and pointwise baselines
  gat.py                 GATv2 baseline (target conditioning, scatter attention, input-gradient attribution)
  policy.py              selection variants, validity set, candidate features, tree/forest distillation,
                         greedy exception learning
  propagation.py         three propagation mechanisms, BIC inference of mechanism and timers
  simulator.py           event-driven snapshots, trajectory accuracy
  experiments.py         E1-E9 (including e1_rep and the multi-seed E7/E8/E9)
  plotting.py            seven figures in English and Chinese (results/figures, results/figures_zh)
scripts/
  run_experiments.py     runs the suite and writes results/tables + results/figures
  summarize.py           prints the statistics behind each table of the paper
  stats_repeats.py       mean +- standard deviation and paired Wilcoxon tests for the repeated runs
  slack_stats.py         scale of the normalised slack s for random expressions and template seeds
data/                    18 Internet Topology Zoo graphs used in the paper
results/tables/          one CSV per experiment
results/figures/         figures as PNG and PDF
results/figures_zh/      the same figures with Chinese labels
```

## Requirements

Python 3.10 or newer.

```
pip install -r requirements.txt
```

The GATv2 baseline runs on CPU; no GPU is required.

## Reproducing the results

Run everything (about 1.5 hours on a 22-core CPU, single process):

```
python scripts/run_experiments.py
```

Run a subset of the experiments, for example the baseline and its repeated searches:

```
python scripts/run_experiments.py --only e1,e1rep
```

`--quick` reduces the number of repetitions for a fast sanity check.

Print the statistics behind the tables, and the repeated-run summaries (mean +- standard
deviation over seeds, paired Wilcoxon signed-rank tests on the same instances):

```
python scripts/summarize.py
python scripts/stats_repeats.py
python scripts/slack_stats.py
```

Regenerate the figures in both languages:

```
python -c "import sys; sys.path.insert(0,'.'); from src import plotting as P; [ (P.set_lang(l), P.make_figures('results')) for l in ('en','zh') ]"
```

Every experiment fixes its seeds. The symbolic search is stochastic in the random restarts
of constant refinement: over five search seeds the standard deviation over seeds averages
0.025 in decision-pair accuracy, with occasional wide excursions on single instances
(E1r in Section VI-B of the paper).

## Experiments

| id | content | size | where |
|---|---|---|---|
| E1 | metric recovery: hop-count / linear-additive / GATv2 / ours | 9 topologies x 4 families x 2 seeds = 72 instances | Table III, Figure 1 |
| E1r | repeatability of the search: the 72 instances x 5 search seeds | 360 rows | Section VI-B |
| E2 | observation rate rho in {0.10, 0.25, 0.50, 1.00} and reporting-error rate epsilon in {0, 0.05, 0.10} | 4 topologies x 2 families x 6 settings | Table IV, Figure 2 |
| E3 | observation-source ablation (structure / physical / semantic / combined) + pointwise regression | 4 topologies x 2 seeds x 2 rates | Table V, Figure 3 |
| E4 | selection variants (sp / ecmp / lp_snr / hop / avoid), rule distillation, exception learning | 4 topologies x 2 seeds x 5 variants | Table VI, Figure 4 |
| E5 | propagation mechanism and timers | 9 topologies x 3 mechanisms x 2 noise levels x 2 fractions x 8 = 864 runs | Table VII, Figure 5 |
| E6 | emulator and factorial error decomposition (inferred / true-metric / true-timers / oracle / static) | 4 topologies x 3 families | Table VIII, Figure 6 |
| E7 | constraint weight lambda in [0, 3] at six values (4 seeds); E7b slack weight w in {0.1, 0.3, 1, 3} | 2 topologies x 4 seeds x 2 rates x 6 lambdas x 2 variants = 192 rows; 8 instances x 4 w | Table X |
| E8 | template-seed / constant-refinement 2x2 ablation (4 seeds); template-free PySR-style GP on all 72 instances | 4 topologies x 2 families x 4 seeds x 4 cells = 128 rows; 72 instances | Table IX |
| E9 | out-of-family metrics (sqrt(l) in grammar, exp(1.5u) outside) and 10% mis-reported readings (with/without truncation), 4 seeds | 4 topologies x 4 seeds x 5 settings = 80 rows | Table XI |

## Headline results

- **E1** ours acc 0.992, decision-pair accuracy 0.981, median metric error 0.040; linear-additive
  0.912 / 0.670 / 0.127; GATv2 0.608 / 0.538; hop-count 0.757 / 0.000. Exact recovery 0.208.
- **E1r** per-instance mean 0.977 +- 0.047 over 5 search seeds, best-of-5 0.995, median error 0.042;
  paired p = 1.0e-13 (hop-count), 6.5e-9 (linear-additive), 1.7e-13 (GATv2).
- **E2** rho 0.10 to 1.00: 0.959 to 0.987; epsilon = 0.10 at rho = 0.25: 0.907, consistency 0.886.
- **E3** structure only 0.933 (rho = 0.10) to 0.994 (rho = 0.25); pointwise regression 0.640.
- **E4** sp/ecmp symbolic 1.000/0.999; lp_snr forest 1.000 against symbolic 0.680; hop detected 0.5;
  avoid exception F1 0.318.
- **E5** mechanism identification 0.900 (0.958-1.000 with complete noiseless observations);
  T exact 82.4%, R exact 92.7%.
- **E6** inferred 0.988 / 0.982 / 0.987 against static 0.965 / 0.931 / 0.931; the error is almost
  entirely the metric main effect.
- **E7** (4 seeds, 192 rows) decision-pair accuracy 0.962 / 0.958 / 0.953 / 0.957 / 0.948 / 0.916 for
  lambda = 0 / 0.05 / 0.10 / 0.30 / 1.0 / 3.0, consistency 0.994 / 0.989 / 0.973 / 0.969 / 0.813 / 0.726;
  paired p against lambda = 0.10: 0.47 / 0.49 / - / 0.84 / 0.84 / 0.011, so the nominal dip at 0.10 is
  sampling noise and only lambda = 3.0 is significantly worse. E7b gives identical per-instance
  results for all four slack weights (0.989 / 0.029).
- **E8** (4 seeds) template+refine 0.977 +- 0.033 / 0.027 / exact 0.438; template-only 0.966 +- 0.041 /
  0.093 / 0.156 (p = 0.077); random+refine 0.926 +- 0.082 / 0.100 / 0.062 (p = 9.8e-4); vanilla GP
  0.921 +- 0.095 / 0.101 / 0.062 (p = 1.7e-3); on all 72 instances vanilla GP reaches 0.982 / 0.940 /
  0.090 / 0.042.
- **E9** (4 seeds) out-of-family 0.995 +- 0.009 / 0.020 / 0.998; out-of-grammar 0.996 +- 0.009 / 0.026 /
  0.998; clean 0.971 +- 0.043 / 0.038 / 0.935; outlier10 truncated 0.953 +- 0.103 / 0.027 / 0.956
  (p = 0.88 against clean); not truncated 0.671 +- 0.404 / 0.057 / 0.000 (p = 3.0e-3).

## Data

The 18 graphs in `data/` are from the Internet Topology Zoo (http://www.topology-zoo.org/,
mirror https://github.com/pipoomm/topologyzoo). Link features (delay, loss, utilisation, SNR) are
synthesised from node coordinates and a fixed seed; the generation rule is documented in
`src/data.py`.

## Licence

MIT. See `LICENSE`.
