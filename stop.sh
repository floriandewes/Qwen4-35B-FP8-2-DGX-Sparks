#!/usr/bin/env bash
# Stop both ranks of this copy. The original single-Spark container is a different name and is left alone.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

[[ "$CONTAINER_NAME" != "$ORIGINAL_CONTAINER" ]] || die "refusing to stop: container name matches the original recipe"

stop_here() {
  if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    log "No container named $CONTAINER_NAME here"
    return 0
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == true ]]; then
    log "Stopping $CONTAINER_NAME here (up to ${STOP_TIMEOUT:-30}s)"
    docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null || true
  fi
  docker rm -f "$CONTAINER_NAME" >/dev/null
  log "Removed $CONTAINER_NAME here"
}

stop_worker() {
  [[ -n "${WORKER:-}" ]] || return 0
  if ! ssh $SSH_OPTS -- "$WORKER" true >/dev/null 2>&1; then
    log "WARN: cannot reach $WORKER, so rank 1 was not stopped"
    return 0
  fi
  if ! ssh $SSH_OPTS -- "$WORKER" docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    log "No container named $CONTAINER_NAME on $WORKER"
    return 0
  fi
  log "Stopping $CONTAINER_NAME on $WORKER"
  ssh $SSH_OPTS -- "$WORKER" docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null || true
  ssh $SSH_OPTS -- "$WORKER" docker rm -f "$CONTAINER_NAME" >/dev/null
  log "Removed $CONTAINER_NAME on $WORKER"
}

# Rank 0 first, then the follower, same order as the GLM recipe.
stop_here
stop_worker
