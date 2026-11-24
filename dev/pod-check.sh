#!/usr/bin/env bash
# Run the RunPod installation in a plain Ubuntu container and check the result.
#
#   dev/pod-check.sh                      # the whole path, with the CPU build of PyTorch
#   CODESEARCH_TORCH=gpu dev/pod-check.sh  # with the GPU build (several GB to download)
#   UBUNTU=22.04 dev/pod-check.sh         # on another Ubuntu release
#
# A pod is a container started from an Ubuntu image, with a disk at /workspace
# that outlives it. This starts such a container, clones what is committed
# into /workspace, runs deploy/runpod/pod.sh there, and then:
#
#   1. runs the test suite against the services that script installed,
#   2. indexes a small repository, reads its history, and asks the running
#      application one question of each kind,
#   3. throws the container away and starts a new one on the same /workspace,
#      which is what stopping and starting a pod does, and checks that the
#      index is still there and still consistent.
#
# What it cannot check is the one thing a rented GPU adds: that the models
# run on it. Without a GPU they run on the CPU here, as `codesearch device` says.
#
# Needs Docker with about 5 GB of memory.
set -euo pipefail

UBUNTU="${UBUNTU:-24.04}"
TORCH="${CODESEARCH_TORCH:-cpu}"
SAMPLE="https://github.com/pallets/itsdangerous"
NAME="itsdangerous"

source_repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
volume="codesearch-pod-check"

cleanup() { docker volume rm --force "$volume" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
docker volume create "$volume" >/dev/null

# Run a script, given on standard input, as root in a fresh container.
pod() {
  { cat <<'PRELUDE'; cat; } | docker run --rm --interactive \
    --volume "$volume:/workspace" \
    --volume "$source_repo:/src:ro" \
    --env CODESEARCH_TORCH="$TORCH" \
    --env CODESEARCH_DEVICE=auto \
    --env SAMPLE="$SAMPLE" --env NAME="$NAME" \
    "ubuntu:$UBUNTU" bash -euo pipefail -s
# The installation has to succeed and, beyond that, run nothing that is not
# there: a shell carries on after "command not found" unless it is told not to.
setup() {
  /workspace/codesearch/deploy/runpod/pod.sh setup 2>&1 | tee /tmp/setup.log
  if grep --quiet "command not found" /tmp/setup.log; then
    echo "FAILED: the installation ran a command that does not exist" >&2
    exit 1
  fi
}
PRELUDE
}

printf '\n#### First start of the pod: install, test, index, ask\n'
pod <<'POD'
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null
apt-get install -y -q --no-install-recommends ca-certificates git >/dev/null
git config --global --add safe.directory '*'
git clone --quiet /src /workspace/codesearch
cd /workspace/codesearch

setup
. /workspace/codesearch-data/env.sh

step() { printf '\n== %s\n' "$*"; }
expect() {
  local what="$1" wanted="$2" reply
  shift 2
  reply="$(curl --silent --show-error --fail "$@")"
  if ! grep --quiet --fixed-strings -- "$wanted" <<<"$reply"; then
    printf 'FAILED: %s\n  expected to find: %s\n  got: %.400s\n' "$what" "$wanted" "$reply" >&2
    exit 1
  fi
  printf 'ok: %s\n' "$what"
}
post() {
  local what="$1" wanted="$2" path="$3" body="$4"
  expect "$what" "$wanted" --header 'Content-Type: application/json' --data "$body" "http://127.0.0.1:8000$path"
}

step "The test suite, against the services the script installed"
if [ "$CODESEARCH_TORCH" = "gpu" ]; then
  env --unset=UV_NO_SYNC uv sync --locked --no-default-groups --group gpu --group dev
else
  env --unset=UV_NO_SYNC uv sync --locked
fi
pytest -q -p no:cacheprovider

step "Index a small repository and read its history"
git clone --quiet "$SAMPLE" "$CODESEARCH_REPOS_DIR/$NAME"
codesearch index "$CODESEARCH_REPOS_DIR/$NAME" --repo "$NAME"
codesearch history "$CODESEARCH_REPOS_DIR/$NAME" --repo "$NAME" --no-github
codesearch verify --repo "$NAME"

step "Ask the running application"
deploy/runpod/pod.sh serve >/workspace/codesearch-data/logs/serve.log 2>&1 &
for _ in $(seq 1 60); do
  curl --silent --fail http://127.0.0.1:8000/health >/dev/null && break
  sleep 1
done
expect "the services are healthy" '"status":"ok"' http://127.0.0.1:8000/health
expect "the web page is served" '<title>Code Search</title>' http://127.0.0.1:8000/
expect "the repository is listed" "\"name\":\"$NAME\"" http://127.0.0.1:8000/api/info
post "search by name" '"symbol":"URLSafeSerializer' /api/search \
  "{\"repo\":\"$NAME\",\"query\":\"URLSafeSerializer\",\"mode\":\"symbol\"}"
post "search by meaning, reranked (loads both models)" '"stage":"rerank"' /api/search \
  "{\"repo\":\"$NAME\",\"query\":\"how is an expired signature detected\",\"mode\":\"rerank\"}"
post "impact of a definition" '"dependents":[{' /api/impact \
  "{\"repo\":\"$NAME\",\"symbol\":\"Signer.get_signature\"}"
post "history of a definition" '"commits":[{' /api/changes \
  "{\"repo\":\"$NAME\",\"query\":\"Signer.sign\",\"mode\":\"symbol\"}"

step "Stop everything the way the guide says to before stopping a pod"
deploy/runpod/pod.sh stop
POD

printf '\n#### The pod was stopped and started: a new container, the same /workspace\n'
pod <<'POD'
cd /workspace/codesearch
if command -v psql >/dev/null; then
  echo "FAILED: this container was supposed to be new" >&2
  exit 1
fi
setup
. /workspace/codesearch-data/env.sh
codesearch verify --repo "$NAME"
codesearch search "URLSafeSerializer" --repo "$NAME" --mode symbol --limit 3
deploy/runpod/pod.sh stop
POD

printf '\n#### The pod installation works, and its data survives a restart\n'
