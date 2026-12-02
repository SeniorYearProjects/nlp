#!/usr/bin/env bash
# Starts a job chain on a fresh Colab GPU session, unattended: retries until Colab has a free GPU (it answers 503
# when out of capacity), unpacks the code, mounts Drive (raises a desktop notification with the consent link as soon
# as Colab asks, and retries until it is approved), starts the chain, then hands over to keepalive.sh and
# autostop.sh, which download the listed result files into results/ and stop the session when the chain ends.
# Run it with systemd-run --user so it survives editor restarts (not reboots); it logs to runs/launch_SESSION.log.
# Usage: GPUS="A100 G4" colab/launch.sh SESSION colab/chain_x.sh [RESULT_FILE ...]   (paths relative to Drive runs/)
set -u
export PATH="$HOME/.local/bin:$PATH"
session=$1 chain=$2
shift 2
cd "$(dirname "$0")/.." || exit 1
repo=$PWD
name=$(basename "$chain" .sh)
history="$HOME/.config/colab-cli/history/$session.jsonl"
mkdir -p runs
exec >> "runs/launch_$session.log" 2>&1

say() {
    echo "$(date +%H:%M:%S) $*"
}

auth_requests() {
    local n
    n=$(grep -c drive_auth_needed "$history" 2>/dev/null)
    echo "${n:-0}"
}

mount_drive() {
    local before pid uri
    before=$(auth_requests)
    timeout 300 colab drivemount -s "$session" < /dev/null > "/tmp/franco_mount_$session.out" 2>&1 &
    pid=$!
    for _ in $(seq 60); do
        [ "$(auth_requests)" -gt "$before" ] && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
    done
    if [ "$(auth_requests)" -gt "$before" ]; then
        uri=$(python3 -c "
import json, sys
uris = [d['uri'] for d in map(json.loads, open(sys.argv[1])) if d.get('event_type') == 'drive_auth_needed']
print(uris[-1])" "$history")
        say "APPROVE_DRIVE $uri"
        notify-send -u critical "Colab $session: approve Drive within 2 minutes" "$uri"
    fi
    wait "$pid"
    grep -q "Mounted at" "/tmp/franco_mount_$session.out"
}

got=""
while [ -z "$got" ]; do
    for gpu in ${GPUS:-A100 G4}; do
        if timeout 300 colab new -s "$session" --gpu "$gpu" < /dev/null 2>&1 | grep -q "Session READY"; then
            got=$gpu
            break
        fi
    done
    [ -n "$got" ] || { say "no GPU free"; sleep 120; }
done
say "$session on $got"

tar czf "/tmp/$session.tgz" --exclude=__pycache__ franco scripts colab tests requirements.txt
timeout 300 colab upload -s "$session" "/tmp/$session.tgz" /content/code.tgz < /dev/null > /dev/null 2>&1
setup='mkdir -p /content/work /content/logs && tar xzf /content/code.tgz -C /content/work && pip install -q -r /content/work/requirements.txt && echo SETUP_"DONE"'
(echo "$setup"; sleep 90) | timeout 150 colab console -s "$session" 2>&1 | grep -aq SETUP_DONE || say "setup not confirmed"

attempt=1
until mount_drive; do
    if [ "$attempt" -ge 12 ]; then
        say "Drive never approved, stopping $session"
        timeout 120 colab stop -s "$session" < /dev/null
        exit 1
    fi
    attempt=$((attempt + 1))
done
say "Drive mounted"

# The console echoes the command, so the marker is split with quotes to only match the real output.
(echo "cd /content/work && setsid nohup sh $chain > /dev/null 2>&1 < /dev/null & sleep 3; pgrep -f $name > /dev/null && echo CHAIN_\"STARTED\""; sleep 15) \
    | timeout 60 colab console -s "$session" 2>&1 | grep -aq CHAIN_STARTED || { say "chain did not start"; exit 1; }
say "started $chain"

systemd-run --user --unit="franco-$session-keepalive" bash "$repo/colab/keepalive.sh" "$session"
systemd-run --user --unit="franco-$session-autostop" bash "$repo/colab/autostop.sh" "$session" "$name.log" "$name" "$@"
