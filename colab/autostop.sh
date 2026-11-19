#!/usr/bin/env bash
# Waits until a job chain on a Colab session finishes (marker in its log under /content/logs or the Drive runs/
# folder, or its process gone on two checks in a row), downloads the
# listed result files (paths relative to the Drive runs/ folder) into results/ and stops the session. Gives up if
# the session disappears. Run it outside the editor (systemd-run --user) so it survives editor restarts.
# Usage: colab/autostop.sh SESSION CHAIN_LOG PROCESS_PATTERN [RESULT_FILE ...]
set -u
export PATH="$HOME/.local/bin:$PATH"
session=$1 chain_log=$2 pattern=$3
shift 3
runs=/content/drive/MyDrive/franco-nlp/runs
cd "$(dirname "$0")/../results" || exit 1

missing=0 stopped=0
while true; do
    # The console echoes the probe itself, so the quotes keep the state words in the echo from matching the parser.
    probe="grep -qs CHAIN_COMPLETE /content/logs/$chain_log $runs/$chain_log && echo STATE=\"DONE\" || (pgrep -f '$pattern' > /dev/null && echo STATE=\"RUNNING\" || echo STATE=\"STOPPED\")"
    state=$( (echo "$probe"; sleep 20) | timeout -k 10 60 colab console -s "$session" 2>&1 | sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' | grep -aoE "STATE=(DONE|RUNNING|STOPPED)" | tail -1)
    state=${state#STATE=}
    echo "$(date +%H:%M) $session ${state:-NO_REPLY}"
    [ "$state" = STOPPED ] && stopped=$((stopped + 1)) || stopped=0
    [ "$state" = DONE ] && break
    [ "$stopped" -ge 2 ] && break
    if [ -z "$state" ] && listing=$(timeout -k 10 60 colab sessions < /dev/null 2>&1) && ! grep -q "^\[$session\]" <<< "$listing"; then
        missing=$((missing + 1))
        [ "$missing" -ge 2 ] && { echo "SESSION_GONE $session"; exit 1; }
    else
        missing=0
    fi
    sleep 120
done

for file in "$chain_log" "$@"; do
    timeout -k 10 60 colab download -s "$session" "$runs/$file" "$(echo "$file" | tr '/' '_')" < /dev/null > /dev/null 2>&1 && echo "downloaded $file"
done
timeout -k 10 120 colab stop -s "$session" < /dev/null 2>&1 | tail -1
echo "AUTO_STOPPED $session: $state"
