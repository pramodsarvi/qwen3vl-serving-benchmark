#!/usr/bin/env bash
# Build the benchmark image from the current commit. Refuses a dirty tree, so an image tag always
# names exactly the code inside it (FORCE=1 to build anyway, tagged <commit>-dirty).
#   docker/build.sh                # qwen3vl-bench:<commit> and qwen3vl-bench:latest
#   WITH_DALI=0 docker/build.sh    # without the DALI environment (smaller)
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$(git rev-parse --short HEAD)
if ! git diff --quiet HEAD || [ -n "$(git ls-files --others --exclude-standard)" ]; then
  [ "${FORCE:-0}" = 1 ] || { echo "uncommitted changes: commit first (or FORCE=1)"; git status --short; exit 1; }
  tag=$tag-dirty
fi
docker build -f docker/Dockerfile --build-arg WITH_DALI="${WITH_DALI:-1}" \
  -t "qwen3vl-bench:$tag" -t qwen3vl-bench:latest .
echo "built qwen3vl-bench:$tag"
