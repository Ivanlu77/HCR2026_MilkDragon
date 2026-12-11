#!/usr/bin/env bash
set -eu

pid_file="$1"
shift
printf '%s\n' "$$" > "$pid_file"
exec "$@"
