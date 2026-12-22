#!/usr/bin/env bash
# The PowerShell entry point passes paths and arguments separately.
set -euo pipefail
umask 077
if [[ $EUID == 0 || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo 'Choose an ordinary WSL user with -LinuxUser and a valid -Instance.' >&2
    exit 2
fi
prefix="$HOME/.local/share/triton-guard/$2"
case "$1" in
    install)
        mkdir -p -- "$(dirname -- "$prefix")"
        exec /bin/bash ./install.sh "$prefix"
        ;;
    run)
        if [[ ! -x "$prefix/bin/triton-guard" ]]; then
            echo 'Use -Install first for this distribution, user and instance.' >&2
            exit 2
        fi
        cwd=$(wslpath -a -u "$3")
        shift 3
        cd -- "$cwd"
        exec "$prefix/bin/triton-guard" "$@"
        ;;
    *) exit 2 ;;
esac
