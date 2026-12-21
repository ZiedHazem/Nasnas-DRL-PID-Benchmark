#!/usr/bin/env bash
# Full pipeline: model check, training, evaluation, statistics, figure data and figures.
# Training takes about 20 h on a 2-core CPU (no GPU needed).
#   SKIP_TRAINING=1 ./reproduce_paper.sh   -> reuse the trained policies already in runs/ (evaluation and figures only)
set -e
cd "$(dirname "$0")"
mkdir -p logs results

# 0) Check the aircraft model against Section 2.11 (trim and linear modes)
python3 check_model.py

# 1) Train 5 algorithms x 5 seeds: 200,000 agent steps at 20 Hz, attitude-command interface
if [ -z "$SKIP_TRAINING" ]; then
  ./run_training.sh
fi

# 2) Evaluate all policies and the PID baseline on the 5 trajectories
#    (1 nominal + 10 parametric + 10 wind episodes per trajectory, policy and seed; writes results/episodes.csv,
#     results/histories/*.npz and results/latency_ms.json)
python3 evaluate.py --runs runs --seeds 0 1 2 3 4 --n-stochastic 10 --out results

# 3) Result tables and statistics (results/tables/), and every number quoted in the paper (results/numbers.json)
python3 analysis.py --results results --runs runs
python3 calc_numbers.py

# 4) Additional experiments: TD3 (1M steps), PPO (2M steps) and the TD3-M ablation, with their statistics
#    (results_extra/numbers_extra.json); about 15 h more on a 2-core CPU
if [ -z "$SKIP_TRAINING" ]; then
  ./run_extra.sh
else
  python3 evaluate.py --runs runs_long --algos TD3 PPO --out results_long
  python3 evaluate.py --runs runs_abl --algos TD3M --out results_abl
  python3 calc_extra.py
  python3 export_extra_data.py --out ../matlab/data
fi
python3 calc_profile.py --mat ../matlab/data   # multi-criteria profile (Figure 12)

# 5) Data for the MATLAB figures (Figures 2-10)
python3 export_matlab_data.py --out ../matlab/data
python3 openloop_doublet.py  --out ../matlab/data/openloop.mat

# 6) Figures: run make_all_figures.m in MATLAB from ../matlab (or GNU Octave, if installed)
if command -v octave >/dev/null 2>&1; then
  (cd ../matlab && octave --no-gui -q --eval "make_all_figures")
else
  echo "Now open MATLAB in ../matlab and run: make_all_figures"
fi
