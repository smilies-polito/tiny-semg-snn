# tiny-semg-snn

Code for the paper [*Tiny Spiking Network for Adaptive sEMG Gesture Recognition*](https://arxiv.org/abs/2612.03573) (arXiv:2612.03573).

A small spiking network reads sEMG as one continuous signal and makes a decision every 10 ms. Its encoder has resonator bands, a two-stage leaky cascade and send-on-delta events; 64 LIF neurons and a leaky readout follow. On a new session the network stays frozen and is recalibrated forward only, in one read of a few labelled repetitions per gesture: the readout is refitted and an event skip path from the encoder's slow stages to the readout is added, both solved from running sums. Datasets: Ninapro DB6 and GrabMyo, cross-session.

## Install

```bash
uv sync          # Python >= 3.10, the locked environment
```

## Data

```bash
uv run python -m bioadapt.data.db6 download && uv run python -m bioadapt.data.db6 prepare
uv run python -m bioadapt.data.grabmyo download && uv run python -m bioadapt.data.grabmyo prepare
```

Both are public (Ninapro DB6, GrabMyo v1.1.0 on PhysioNet). The data goes to `$DATA_ROOT` (default `../datasets`):
`raw/` as downloaded, `prepared/r1000/` resampled to 1 kHz.

## Run

Every command is `uv run python -m bioadapt <command> <dataset> [key=value ...]`, with `<dataset>` `db6` or
`grabmyo`. Without `subject=`, `train` and `score` go through every subject of the dataset.

```bash
uv run python -m bioadapt train db6 device=cuda   # train the network, one per subject (a trained one is skipped)
uv run python -m bioadapt score db6               # recalibrate it on every later session, k = 1..4, and score
uv run python -m bioadapt lda db6                 # the LDA baseline, retrained on the same calibration
uv run python -m bioadapt summarize db6           # the paper's numbers from every scored Run (means, paired tests)
uv run python -m bioadapt tune db6                # optional: choose the ridge strengths again (rewrites conf/picks.json)
```

One subject: `train db6 subject=3 device=cuda`, then `score db6 subject=3`. Tests: `uv run make test`.

The protocol (`protocol.py`): on DB6 the network trains on sessions 1-5 (repetitions 1-10; 11-12 choose the epoch), and every later session is calibrated on its first k repetitions of every gesture and scored on repetitions 5-12. On GrabMyo it trains on day 1 (trials 1-6; trial 7 chooses the epoch), and days 8 and 29 are calibrated on trials 1..k and scored on trials 4-7. The ridge strengths in `conf/picks.json` are chosen on DB6 session 6 and on five GrabMyo subjects (`dataset.tuning_subjects`), which are not reported; each skip path setting (`recalibration.skip.stages`: `slow` or `all`) has its own.

## Reproducing the paper

The paper averages three seeds: run `train` and `score` with `seed=0`, `seed=1` and `seed=2`, then `summarize`, which prints every row below for every network and recalibration it finds scored.

| In the paper | Commands (on both datasets) |
|---|---|
| Recalibrated accuracy, per session and per class, LDA, budget k (Figs. 4-5, Table I) | `train`, `score`, `lda` |
| Encoder ablation (Fig. 6a) | `train` and `score` with `net=bands1`, `bands2`, `bands4`, `slow-only`, `fast-only`, `dendrites` (DB6), `no-dendrites` (GrabMyo) |
| Time constants and event step (Section IV-B) | `train` and `score` with e.g. `network.taus_ms=[10,200]` or `network.delta_rel=0.4`, each in its own `runs_dir=` |
| Skip path, every stage (Fig. 6b) | `score recalibration.skip.stages=all recalibration.name=every-stage` |
| Skip path, no logarithm (Fig. 6b) | `score recalibration.skip.stages=all recalibration.skip.log=false recalibration.skip.step=0.25 recalibration.name=no-log` |
| Skip path, analogue (Fig. 6b) | `score recalibration.skip.stages=all recalibration.skip.analogue=true recalibration.name=analogue` |
| No skip path (Fig. 6b) | the `refit` rows of the default `score` |

The no-logarithm and analogue rows of Fig. 6b read every stage, as the commands above do, and are compared with the paper's skip path (the default, slow stages only).

## Changing settings

Every setting lives in `src/bioadapt/conf/<dataset>.yaml`; any key can be overridden on the command line, and a key that does not exist is an error. A few examples:

```bash
... train db6 seed=1                                  # another seed (Runs are kept per seed)
... train db6 net=bands4                              # a network preset of conf/nets/, merged over the YAML
... train grabmyo net=no-dendrites
... train db6 network.taus_ms=[10,200] runs_dir=runs-tau200   # any network or training key
... score db6 recalibration.skip.stages=all recalibration.name=every-stage
```

A network changed with `net=` gets its own Run folder; one changed with `network.*` keys does not, so give it its own `runs_dir=`. A changed skip path is a recalibration of the same trained network: `recalibration.name` keeps its scores apart from the default ones.

## Results

A Run is one network, one subject and one seed: `runs/<dataset>/<net>/seed<seed>/subject<subject>/`.

- `train` writes `config.yaml` (the full configuration), `model.pt`, `curves.csv` (per epoch) and `scores.json` (on the held-out repetitions of the training sessions).
- `score` prints every session's accuracy and writes `recal.json` (or `recal-<name>.json`): one row per session, `k` and `part`, where `part` is `none` (no recalibration), `refit` (the readout refit alone) or `both` (refit and skip path, the method), with `accuracy`, `balanced_accuracy` and `macro_f1`. `role` is `report`, or `tune` for the sessions that choose the ridge strengths. `predictions.parquet` holds every decision without recalibration and with it at k = 3.
- `lda` writes `runs/<dataset>/lda/`.
- `summarize` prints, from all of these, the means over sessions and seeds per subject and then over subjects, and every comparison as mean ± standard error over subjects, subjects above / all and the Wilcoxon signed-rank p. Its per-class accuracies pool the decisions of every seed; the paper's per-class figures (Fig. 4b and the text around it) use seed 0, so they can differ by about one point.

Accuracy counts every 10 ms decision of the scored repetitions, rest and transitions included.

## Citation

```bibtex
@misc{caviglia2026tinyspikingnetworkadaptive,
  title         = {Tiny Spiking Network for Adaptive sEMG Gesture Recognition},
  author        = {Alessio Caviglia and Filippo Marostica and Alessandro Savino and Stefano Di Carlo},
  year          = {2026},
  eprint        = {2612.03573},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NE},
  url           = {https://arxiv.org/abs/2612.03573}
}
```

## License

MIT, see `LICENSE`.
