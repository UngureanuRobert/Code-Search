#!/usr/bin/env bash
# Run codesearch on a rented GPU machine that has no Docker inside: a RunPod pod.
#
#   deploy/runpod/pod.sh setup     install everything, start the services, check the GPU
#   deploy/runpod/pod.sh start     start the services
#   deploy/runpod/pod.sh stop      stop them cleanly (do this before stopping the pod)
#   deploy/runpod/pod.sh status    say what is running
#   deploy/runpod/pod.sh serve     run the web page and the API
#   deploy/runpod/pod.sh answers MODEL   answer with a free model served by Ollama
#                                        ("answers claude": the paid API instead)
#
# docs/runpod.md is the guide that goes with this script.
#
# A pod is itself a container. It cannot run Docker, it has no service manager,
# and everything outside /workspace is thrown away when the pod stops. So the
# three services are installed as ordinary programs and started by this script,
# and everything worth keeping (the database, the vectors, the models, the
# Python environment, the repositories) lives under /workspace.
#
# `setup` is safe to run again. After a pod restart it reinstalls the system
# packages, which takes a minute, and finds the data where it left it.
set -euo pipefail

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${CODESEARCH_DATA:-/workspace/codesearch-data}"
PORT="${CODESEARCH_PORT:-8000}"

# The versions the rest of the project is developed and tested with.
QDRANT_VERSION="v1.19.1"
UV_VERSION="0.12.22"
NODE_LINE="latest-v24.x"
OLLAMA_VERSION="0.40.3"

say() { printf '\n== %s\n' "$*"; }
die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

postgres_bin() {
  # Ubuntu installs each PostgreSQL version in a directory of its own and puts
  # none of the server programs on the PATH.
  local found
  found="$(find /usr/lib/postgresql -maxdepth 2 -name bin -type d 2>/dev/null | sort -V | tail -n 1)"
  [ -n "$found" ] || die "PostgreSQL is not installed; run: $0 setup"
  printf '%s' "$found"
}

# From /, because the postgres user may not enter the directory this was called from.
as_postgres() { (cd / && runuser -u postgres -- "$@"); }

# --- installing --------------------------------------------------------------------------

install_packages() {
  say "System packages (lost at every pod restart, so installed every time)"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q --no-install-recommends ca-certificates curl git nano procps xz-utils tmux postgresql-common
  # The PostgreSQL package would create a database under /var/lib, outside
  # /workspace, where the next restart deletes it. This one is created below.
  install -d /etc/postgresql-common/createcluster.d
  echo "create_main_cluster = false" >/etc/postgresql-common/createcluster.d/codesearch.conf
  apt-get install -y -q --no-install-recommends postgresql postgresql-contrib redis-server
}

install_qdrant() {
  [ -x "$DATA/bin/qdrant" ] && return
  say "Qdrant $QDRANT_VERSION"
  # The statically linked build: it does not depend on the C library of
  # whichever Ubuntu release the pod's image happens to be.
  local url="https://github.com/qdrant/qdrant/releases/download/$QDRANT_VERSION/qdrant-x86_64-unknown-linux-musl.tar.gz"
  curl --fail --location --silent --show-error "$url" | tar -xz -C "$DATA/bin" qdrant
  "$DATA/bin/qdrant" --version
}

install_uv() {
  [ -x "$DATA/bin/uv" ] && return
  say "uv $UV_VERSION"
  curl --fail --location --silent --show-error "https://astral.sh/uv/$UV_VERSION/install.sh" |
    env UV_INSTALL_DIR="$DATA/bin" UV_NO_MODIFY_PATH=1 sh
}

install_node() {
  [ -x "$DATA/node/bin/node" ] && return
  say "Node.js, to build the web page"
  local base="https://nodejs.org/dist/$NODE_LINE" line sum file
  line="$(curl --fail --silent --show-error "$base/SHASUMS256.txt" | grep 'linux-x64.tar.xz$')"
  sum="${line%% *}"
  file="${line##* }"
  curl --fail --location --silent --show-error --output "/tmp/$file" "$base/$file"
  echo "$sum  /tmp/$file" | sha256sum --check --quiet
  rm -rf "$DATA/node"
  mkdir -p "$DATA/node"
  tar -xJ --strip-components=1 -C "$DATA/node" -f "/tmp/$file"
  rm -f "/tmp/$file"
}

install_ollama() {
  command -v ollama >/dev/null && return
  say "Ollama $OLLAMA_VERSION, for a local answer model"
  # pciutils: the installer looks for the GPU with lspci.
  apt-get install -y -q --no-install-recommends pciutils zstd >/dev/null
  curl --fail --location --silent --show-error https://ollama.com/install.sh |
    env OLLAMA_VERSION="$OLLAMA_VERSION" sh
}

# Which build of PyTorch to install, and where the models are told to run.
choose_device() {
  if [ -n "${CODESEARCH_TORCH:-}" ]; then
    TORCH="$CODESEARCH_TORCH"
  elif command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    TORCH="gpu"
  else
    TORCH="cpu"
  fi
  # "cuda" and not "auto" on a GPU machine: if the GPU cannot be used, every
  # command stops with an error instead of running at CPU speed on paid time.
  if [ "$TORCH" = "gpu" ]; then DEVICE="${CODESEARCH_DEVICE:-cuda}"; else DEVICE="${CODESEARCH_DEVICE:-cpu}"; fi
}

# The lines that make the application answer with the local model, once one was chosen.
answer_settings() {
  local chosen
  chosen="$(cat "$DATA/answer-model" 2>/dev/null || true)"
  if [ "$chosen" = "claude" ]; then
    echo "export CODESEARCH_ANSWER_PROVIDER=anthropic"
    echo "unset CODESEARCH_OLLAMA_MODEL"
  elif [ -n "$chosen" ]; then
    echo "export CODESEARCH_ANSWER_PROVIDER=ollama"
    echo "export CODESEARCH_OLLAMA_MODEL=\"$chosen\""
  else
    # Nothing chosen: the application's own default. Clear what an earlier
    # choice left in a terminal that sources this again.
    echo "unset CODESEARCH_ANSWER_PROVIDER CODESEARCH_OLLAMA_MODEL"
  fi
}

# The local model chosen with "answers"; nothing if none was, or if the paid API was.
local_model() {
  local chosen
  chosen="$(cat "$DATA/answer-model" 2>/dev/null || true)"
  [ "$chosen" = "claude" ] || printf '%s' "$chosen"
}

write_environment() {
  # Sourced by this script and by every terminal that works with the project.
  # No backquotes inside: the shell would run what is between them while
  # writing the file.
  cat >"$DATA/env.sh" <<EOF
# Written by deploy/runpod/pod.sh; run setup again to change it.
export PATH="$APP/.venv/bin:$DATA/bin:$DATA/node/bin:\$PATH"
export UV_CACHE_DIR="$DATA/uv-cache"
export UV_PYTHON_INSTALL_DIR="$DATA/uv-python"
# "uv run" would first put the default build of PyTorch back, the one for CPUs.
# Commands are run from the environment directly: "codesearch ...", not "uv run".
export UV_NO_SYNC=1
export HF_HOME="$DATA/models"
export TOKENIZERS_PARALLELISM=false
export CODESEARCH_DEVICE="$DEVICE"
export CODESEARCH_REPOS_DIR="$DATA/repos"
export CODESEARCH_WEB_DIR="$APP/web/dist"
# Where a local answer model keeps its files, if one is used.
export OLLAMA_MODELS="$DATA/ollama-models"
export OLLAMA_HOST="127.0.0.1:11434"
$(answer_settings)
# Optional and never created by the script: your own keys, one export per line.
if [ -f "$DATA/secrets.env" ]; then . "$DATA/secrets.env"; fi
EOF
  # Every new terminal gets the environment. The home directory is outside
  # /workspace, so this line is lost at a restart and written again by setup.
  local line=". $DATA/env.sh"
  grep --quiet --fixed-strings --line-regexp "$line" ~/.bashrc 2>/dev/null || echo "$line" >>~/.bashrc
}

install_application() {
  say "Python environment (PyTorch for: $TORCH)"
  cd "$APP"
  # pyproject.toml names the two builds as dependency groups, `cpu` by default.
  if [ "$TORCH" = "gpu" ]; then
    env --unset=UV_NO_SYNC uv sync --locked --no-default-groups --group gpu
  else
    env --unset=UV_NO_SYNC uv sync --locked --no-dev
  fi
  if [ ! -f "$APP/web/dist/index.html" ] || [ "${CODESEARCH_REBUILD_WEB:-}" = "1" ]; then
    say "The web page"
    install_node
    (cd "$APP/web" && npm ci --no-audit --no-fund && npm run build)
  fi
}

check_device() {
  say "Where the models will run"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  fi
  if ! codesearch device; then
    cat >&2 <<'EOF'

The GPU of this machine cannot be used. The usual reason is an NVIDIA driver
older than this build of PyTorch needs: it is built for CUDA 13.0, which needs
driver 580 or newer (the driver version is printed above).

Nothing is wrong with the installation. Terminate this pod and deploy another
one with the "CUDA 13.0" filter set; see docs/runpod.md.
EOF
    exit 1
  fi
}

# --- running -----------------------------------------------------------------------------

start_postgres() {
  local bin data="$DATA/postgres"
  bin="$(postgres_bin)"
  if [ ! -f "$data/PG_VERSION" ]; then
    say "A new database in $data"
    install -d -o postgres -g postgres -m 700 "$data"
    as_postgres "$bin/initdb" --pgdata "$data" --encoding UTF8 --locale C.UTF-8 \
      --auth-local peer --auth-host scram-sha-256 >/dev/null
  fi
  local have want
  have="$(cat "$data/PG_VERSION")"
  want="$(basename "$(dirname "$bin")")"
  [ "$have" = "$want" ] || die "the database in $data was created by PostgreSQL $have, and this image installs $want; use the template the data was created with"
  # The package may have left a database of its own running on the same port.
  if command -v pg_lsclusters >/dev/null; then
    pg_lsclusters --no-header | while read -r version name _ status _; do
      case "$status" in online*) pg_ctlcluster "$version" "$name" stop || true ;; esac
    done
  fi
  if ! as_postgres "$bin/pg_ctl" --pgdata "$data" status >/dev/null 2>&1; then
    # The server runs as `postgres` and writes its own log.
    touch "$DATA/logs/postgres.log"
    chown postgres:postgres "$DATA/logs/postgres.log"
    as_postgres "$bin/pg_ctl" --pgdata "$data" --log "$DATA/logs/postgres.log" --wait \
      -o "-c listen_addresses=127.0.0.1 -c port=5432" start >/dev/null
  fi
  as_postgres psql --quiet --tuples-only --no-align -c "SELECT 1 FROM pg_roles WHERE rolname = 'codesearch'" | grep --quiet 1 ||
    as_postgres psql --quiet -c "CREATE ROLE codesearch LOGIN PASSWORD 'codesearch'"
  as_postgres psql --quiet --tuples-only --no-align -c "SELECT 1 FROM pg_database WHERE datname = 'codesearch'" | grep --quiet 1 ||
    as_postgres createdb --owner codesearch codesearch
}

ollama_ready() { curl --silent --fail --max-time 2 http://127.0.0.1:11434/api/version >/dev/null; }

start_ollama() {
  ollama_ready && return
  install -d "$DATA/ollama-models"
  nohup setsid ollama serve >>"$DATA/logs/ollama.log" 2>&1 &
  for _ in $(seq 1 30); do
    ollama_ready && return
    sleep 1
  done
  die "Ollama did not start; see $DATA/logs/ollama.log"
}

qdrant_ready() { curl --silent --fail --max-time 2 http://127.0.0.1:6333/readyz >/dev/null; }

start_qdrant() {
  qdrant_ready && return
  install -d "$DATA/qdrant"
  (
    cd "$DATA/qdrant"
    QDRANT__SERVICE__HOST=127.0.0.1 \
      QDRANT__STORAGE__STORAGE_PATH="$DATA/qdrant/storage" \
      QDRANT__STORAGE__SNAPSHOTS_PATH="$DATA/qdrant/snapshots" \
      QDRANT__TELEMETRY_DISABLED=true \
      nohup setsid "$DATA/bin/qdrant" >>"$DATA/logs/qdrant.log" 2>&1 &
  )
  for _ in $(seq 1 60); do
    qdrant_ready && return
    sleep 1
  done
  die "Qdrant did not start; see $DATA/logs/qdrant.log"
}

start_redis() {
  redis-cli -h 127.0.0.1 ping >/dev/null 2>&1 && return
  install -d "$DATA/redis"
  # Only a queue for background jobs: nothing in it is worth writing to disk.
  redis-server --daemonize yes --bind 127.0.0.1 --port 6379 --save '' --appendonly no \
    --dir "$DATA/redis" --logfile "$DATA/logs/redis.log" >/dev/null
  for _ in $(seq 1 20); do
    redis-cli -h 127.0.0.1 ping >/dev/null 2>&1 && return
    sleep 0.5
  done
  die "Redis did not start; see $DATA/logs/redis.log"
}

start_services() {
  say "Services"
  install -d "$DATA/logs" "$DATA/repos"
  start_postgres
  start_qdrant
  start_redis
  if [ -n "$(local_model)" ]; then start_ollama; fi
  (cd "$APP" && alembic upgrade head)
  status
}

stop_services() {
  local bin
  bin="$(postgres_bin)"
  pkill --full "codesearch serve" 2>/dev/null || true
  pkill --exact ollama 2>/dev/null || true
  redis-cli -h 127.0.0.1 shutdown nosave >/dev/null 2>&1 || true
  # Qdrant finishes writing what it holds in memory when asked to stop.
  pkill --exact qdrant 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep --exact qdrant >/dev/null || break
    sleep 1
  done
  if [ -f "$DATA/postgres/PG_VERSION" ]; then
    as_postgres "$bin/pg_ctl" --pgdata "$DATA/postgres" --mode fast --wait stop >/dev/null 2>&1 || true
  fi
  status
}

status() {
  local name
  for name in postgres qdrant redis; do
    if "check_$name" >/dev/null 2>&1; then echo "$name: running"; else echo "$name: stopped"; fi
  done
  if [ -n "$(local_model)" ]; then
    if ollama_ready; then name="running"; else name="stopped"; fi
    echo "answer model $(local_model) (Ollama): $name"
  fi
  if curl --silent --fail --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "web page and API: running on port $PORT"
  else
    echo "web page and API: stopped"
  fi
}

check_postgres() { pg_isready --host 127.0.0.1 --port 5432 --quiet; }
check_qdrant() { qdrant_ready; }
check_redis() { redis-cli -h 127.0.0.1 ping; }

# --- commands ----------------------------------------------------------------------------

[ "$(id -u)" = "0" ] || die "run this as root, which is what a pod's terminal is"
command="${1:-}"
case "$command" in
  setup)
    install -d "$DATA/bin" "$DATA/logs" "$DATA/repos"
    install_packages
    install_qdrant
    install_uv
    # A local answer model chosen earlier: its program is gone with the rest.
    if [ -n "$(local_model)" ]; then install_ollama; fi
    choose_device
    write_environment
    # shellcheck disable=SC1091
    . "$DATA/env.sh"
    install_application
    start_services
    check_device
    say "Ready. In every new terminal:  source $DATA/env.sh"
    ;;
  answers)
    [ -f "$DATA/env.sh" ] || die "nothing is installed yet; run: $0 setup"
    model="${2:-}"
    [ -n "$model" ] || die "which model? for example: $0 answers qwen3.5:9b"
    if [ "$model" = "claude" ]; then
      echo claude >"$DATA/answer-model"
      choose_device
      write_environment
      say "Answers will come from the paid API, which needs a key. Now:  source $DATA/env.sh"
      exit 0
    fi
    # shellcheck disable=SC1091
    . "$DATA/env.sh"
    install -d "$DATA/logs"
    install_ollama
    start_ollama
    say "Downloading $model (several GB for a large one)"
    ollama pull "$model"
    echo "$model" >"$DATA/answer-model"
    choose_device
    write_environment
    say "Answers will be written by $model. Now:  source $DATA/env.sh"
    ;;
  start | stop | status | serve)
    [ -f "$DATA/env.sh" ] || die "nothing is installed yet; run: $0 setup"
    # shellcheck disable=SC1091
    . "$DATA/env.sh"
    case "$command" in
      start) start_services ;;
      stop) stop_services ;;
      status) status ;;
      serve)
        cd "$APP"
        # 127.0.0.1: reachable through an SSH tunnel only. The page has no
        # login, and its Ask tab spends the Anthropic key of whoever runs it.
        exec codesearch serve --host "${CODESEARCH_HOST:-127.0.0.1}" --port "$PORT"
        ;;
    esac
    ;;
  *)
    sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
