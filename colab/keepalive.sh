#!/usr/bin/env bash
# Colab CLI sessions are reclaimed a few minutes after the client goes quiet, so ping each session
# periodically and hold a systemd inhibitor so the laptop does not suspend from idleness meanwhile.
# Exits by itself once none of its sessions has been listed by `colab sessions` twice in a row.
# Usage: colab/keepalive.sh SESSION [SESSION ...]   (stop with Ctrl-C or by killing the process)
set -u
export PATH="$HOME/.local/bin:$PATH"

if [ -z "${KEEPALIVE_INHIBITED:-}" ]; then
    export KEEPALIVE_INHIBITED=1
    exec systemd-inhibit --what=idle:sleep --who="franco-nlp" --why="Colab training keep-alive" --mode=block "$0" "$@"
fi

gone=0
while true; do
    line="$(date +%H:%M:%S)"
    listed=0
    if listing=$(timeout -k 10 60 colab sessions < /dev/null 2>&1); then
        for session in "$@"; do
            grep -q "^\[$session\]" <<< "$listing" && listed=1
        done
        if [ "$listed" = 0 ]; then
            gone=$((gone + 1))
            [ "$gone" -ge 2 ] && { echo "$line no sessions left, exiting"; exit 0; }
        else
            gone=0
        fi
    fi
    for session in "$@"; do
        if (echo 'echo PING_"OK"'; sleep 3) | timeout -k 10 45 colab console -s "$session" 2>&1 | grep -aq PING_OK; then
            line+=" $session=ok"
        else
            line+=" $session=MISS"
        fi
    done
    echo "$line"
    sleep 120
done
