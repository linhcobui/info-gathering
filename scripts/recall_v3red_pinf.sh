#!/usr/bin/env bash
# Recall eval of P_{inf, ctx = h_t} (dcv3red_sd3fm_full_c32_s0) on v3red, split over both GPUs, then the positive
# control; merges the parts into figures/drawercube_recall/recall_v3red_dcv3red_sd3fm_full_c32_s0[_control].csv and
# replots recall_v3red.png. Detached (setsid) so it survives the Claude session. Log: logs/recall_v3red_pinf.log
set -euo pipefail
cd "$(dirname "$0")/.."
R=logdir/sd3fm/dcv3red_sd3fm_full_c32_s0
P=figures/drawercube_recall/pinf_parts
mkdir -p $P/a $P/b $P/ca $P/cb
part() {  # dir, device, first, last, extra
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run $R --out $P/$1 --device $2 --first $3 --last $4 "${@:5}" \
    > logs/recall_v3red_pinf_$1.log 2>&1
}
part a cuda:1 4500 4699 & part b cuda:0 4700 4999 & wait
part ca cuda:1 4500 4699 --control 16 & part cb cuda:0 4700 4999 --control 16 & wait
pixi run python - <<'PY'
import pandas as pd
P, N = "figures/drawercube_recall/pinf_parts", "recall_v3red_dcv3red_sd3fm_full_c32_s0"
for x, y, suf in (("a", "b", ""), ("ca", "cb", "_control")):
    d = pd.concat([pd.read_csv(f"{P}/{x}/{N}{suf}.csv", dtype=str), pd.read_csv(f"{P}/{y}/{N}{suf}.csv", dtype=str)])
    assert list(d.ep.astype(int)) == list(range(4500, 5000))
    d.to_csv(f"figures/drawercube_recall/{N}{suf}.csv", index=False)
PY
pixi run python scripts/plot_drawercube_recall.py --tag v3red
echo ALL DONE
