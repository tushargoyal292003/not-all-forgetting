#!/usr/bin/env bash
# Push the Kaggle runner with the Kaggle API (token in ~/.kaggle/access_token or kaggle.json).
#
#   scripts/kaggle_push.sh C          # refresh the code dataset from git HEAD, then run SESSION_C
#   scripts/kaggle_push.sh C --no-code
#
# API-pushed runs cannot read Kaggle secrets, so the code ships as not-all-forgetting.tar (a shallow
# git clone of HEAD, so runs log the commit) in the private dataset <user>/ctail-code; old versions
# are deleted. CIFAR data comes from <user>/ctail-data. Only committed files are shipped.
set -euo pipefail

SESSION=${1:?usage: kaggle_push.sh SESSION_LETTER [--no-code]}
USER_SLUG=${KAGGLE_USER:-tushargoyal2}
KERNEL=${KAGGLE_KERNEL:-notebook0e6dc31a3f}
REPO=$(cd "$(dirname "$0")/.." && pwd)
KAGGLE=${KAGGLE_CMD:-"uvx --with six kaggle"}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

if [ -n "$(git -C "$REPO" status --porcelain -- src scripts configs notebooks splits pyproject.toml)" ]; then
  echo "commit code changes first: only HEAD is shipped" >&2
  exit 1
fi

if [ "${2:-}" != "--no-code" ]; then
  mkdir -p "$WORK/build" "$WORK/code"
  git clone -q --depth 1 "file://$REPO" "$WORK/build/not-all-forgetting"
  (cd "$WORK/build" && COPYFILE_DISABLE=1 tar --no-mac-metadata --uid 0 --gid 0 --uname root --gname root \
     -cf "$WORK/code/not-all-forgetting.tar" not-all-forgetting)
  cat > "$WORK/code/dataset-metadata.json" <<EOF
{"title": "ctail-code", "id": "$USER_SLUG/ctail-code", "licenses": [{"name": "other"}]}
EOF
  $KAGGLE datasets version -p "$WORK/code" -m "code at $(git -C "$REPO" rev-parse --short HEAD)" --delete-old-versions -q
  # Right after `version`, status can still report the old (now deleted) version as ready, and a
  # kernel pushed then starts with no code attached (Nov 13). Give processing time, then poll.
  sleep 90
  for _ in $(seq 1 30); do
    [ "$($KAGGLE datasets status "$USER_SLUG/ctail-code" 2>/dev/null | tail -1)" = "ready" ] && break
    sleep 10
  done
fi

mkdir -p "$WORK/kernel"
python3 - "$REPO/notebooks/kaggle_runner.ipynb" "$WORK/kernel/$KERNEL.ipynb" "$SESSION" <<'EOF'
import json, re, sys
src, dst, session = sys.argv[1:]
nb = json.load(open(src))
cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and f"SESSION_{session} =" in "".join(c["source"]))
text = re.sub(r"^RUNS = SESSION_\w+$", f"RUNS = SESSION_{session}", "".join(cell["source"]), flags=re.M)
cell["source"] = text.splitlines(keepends=True)
json.dump(nb, open(dst, "w"), indent=1)
EOF
cat > "$WORK/kernel/kernel-metadata.json" <<EOF
{
  "id": "$USER_SLUG/$KERNEL",
  "title": "$KERNEL",
  "code_file": "$KERNEL.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": ["$USER_SLUG/ctail-code", "$USER_SLUG/ctail-data"],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": []
}
EOF
$KAGGLE kernels push -p "$WORK/kernel"
