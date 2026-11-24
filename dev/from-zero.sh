#!/usr/bin/env bash
# Follow the README's quick start from an empty directory, and check the result.
#
#   dev/from-zero.sh
#
# Clones this repository (so only what is committed takes part), starts
# everything with Docker Compose under a project name and volumes of its own,
# indexes a small repository, reads its history, and asks the running API one
# question of each kind. Everything it created is removed at the end.
#
# Needs Docker with about 6 GB of memory, git and curl. The ports the
# application uses must be free: stop a development stack first.
set -euo pipefail

SAMPLE="https://github.com/pallets/itsdangerous"
NAME="itsdangerous"
API="http://127.0.0.1:8000"

source_repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
work="$(mktemp -d)"
compose=(docker compose --project-name codesearch-from-zero --profile app)

cleanup() {
  if [ -d "$work/codesearch" ]; then
    (cd "$work/codesearch" && "${compose[@]}" down --volumes --remove-orphans) || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT

step() { printf '\n== %s\n' "$*"; }

# Ask the API and fail unless the reply contains what is expected.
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
  expect "$what" "$wanted" --header 'Content-Type: application/json' --data "$body" "$API$path"
}

if curl --silent --max-time 2 "$API/health" >/dev/null; then
  echo "Something already answers on $API. Stop it first." >&2
  exit 1
fi

step "A clean copy of what is committed"
git clone --quiet "$source_repo" "$work/codesearch"
cd "$work/codesearch"
git clone --quiet "$SAMPLE" "repos/$NAME"

step "Start everything (the first build downloads PyTorch)"
"${compose[@]}" up --detach --build
for _ in $(seq 1 90); do
  curl --silent --fail "$API/health" >/dev/null && break
  sleep 2
done
expect "the services are healthy" '"status":"ok"' "$API/health"
expect "the web page is served" '<title>Code Search</title>' "$API/"

step "Index the sample repository (downloads the embedding model the first time)"
time "${compose[@]}" exec -T api codesearch index "/repos/$NAME" --repo "$NAME"

step "Read its history"
time "${compose[@]}" exec -T api codesearch history "/repos/$NAME" --repo "$NAME"

step "Ask the running application"
expect "the repository is listed" "\"name\":\"$NAME\"" "$API/api/info"
post "search by name" '"symbol":"URLSafeSerializer' /api/search \
  "{\"repo\":\"$NAME\",\"query\":\"URLSafeSerializer\",\"mode\":\"symbol\"}"
post "search by meaning, reranked (loads both models)" '"stage":"rerank"' /api/search \
  "{\"repo\":\"$NAME\",\"query\":\"how is an expired signature detected\",\"mode\":\"rerank\"}"
post "impact of a definition" '"dependents":[{' /api/impact \
  "{\"repo\":\"$NAME\",\"symbol\":\"Signer.get_signature\"}"
post "history of a definition" '"commits":[{' /api/changes \
  "{\"repo\":\"$NAME\",\"query\":\"Signer.sign\",\"mode\":\"symbol\"}"
post "history by a question" '"stage":"rerank"' /api/changes \
  "{\"repo\":\"$NAME\",\"query\":\"when was support for an old Python version dropped\",\"mode\":\"rerank\"}"

step "From zero: everything answered"
