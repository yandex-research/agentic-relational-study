#!/usr/bin/env bash
# Build the original host layout on a fresh Linux account.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
base="$HOME/agentic-relational-study"
kit="$base/kits/models-v1/input"
stage="$base/setup"
if [[ -e "$base" ]]; then
    echo "Study directory already exists. Leaving it unchanged: $base" >&2
    exit 1
fi
mkdir -p "$stage" "$kit" "$base/runs"
cp "$here"/setup/*.{py,txt,sha256} "$stage/"
cp "$here/../prompts/full-benchmark/input.md" "$stage/"
cp "$stage/input.md" "$kit/README.md"
cp "$here/../results/public-board.csv" "$stage/"
cp "$here/requirements.txt" "$kit/packages.txt"
cd "$stage"
checkout() {
    git init -q "$1"
    git -C "$1" fetch -q --depth=1 "$2" "$3"
    git -C "$1" checkout -q --detach FETCH_HEAD
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
}
checkout upstream https://github.com/PriorLabs/relarena.git 80788a220d846011a4e5e7f8e873673f4aea2b91
checkout tabarena https://github.com/autogluon/tabarena.git 9f3878b882439cb885003b5f978676961b059b6d
uv venv --python /usr/bin/python3 "$kit/venv"
py="$kit/venv/bin/python"
uv pip install --no-deps --python "$py" -r "$kit/packages.txt"
uv pip install --no-deps --python "$py" --target "$stage/support" -r support.txt
include="$kit/venv/lib/python3.12/site-packages/triton/backends/nvidia/include"
cp -R /usr/include/python3.12/. "$include/"
mkdir -p "$include/x86_64-linux-gnu"
cp -R /usr/include/x86_64-linux-gnu/python3.12 "$include/x86_64-linux-gnu/"
(cd "$kit" && sha256sum --quiet -c "$stage/headers.sha256")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
"$py" models.py ${MODEL_CACHE:+"$MODEL_CACHE"}
"$py" "$here/encoders.py" ${PUBMED_SOURCE:+"$PUBMED_SOURCE"}
export PYTHONPATH="$stage/upstream/packages/relarena/src:$stage/upstream/packages/relarena-core/src:$stage/tabarena/packages/bencheval/src:$stage/tabarena/packages/bencheval:$stage/support"
export RELBENCH_CACHE_DIR="$stage/original"
"$py" fetch.py
for dataset in rel-amazon rel-avito rel-event rel-f1 rel-hm rel-stack rel-trial; do
    "$py" prepare.py "$dataset"
done
RELBENCH_CACHE_DIR="$stage/cached" "$py" labels.py ${LABEL_CACHE:+"$LABEL_CACHE"}
"$py" align.py
"$py" audit_data.py
"$py" control.py check full
