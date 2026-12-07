#!/usr/bin/env fish
# Read-only diagnosis for the persistent isaac-radeon-bridge GitHub Actions runner.
# This script never registers, removes, starts, stops, or restarts a runner.

set -l repo_name isaac-radeon-bridge
set -l expected_repo nekomario28/isaac-radeon-bridge
set -l found 0
set -l listener 0
set -l service_known 0
set -l service_active 0
set -l config_matches 0

function emit --argument-names key value
    printf '%s=%s\n' $key $value
end

emit RUNNER_DIAG_EXPECTED_REPO $expected_repo
emit RUNNER_DIAG_HOST (hostname 2>/dev/null; or echo unknown)
emit RUNNER_DIAG_USER (id -un 2>/dev/null; or echo unknown)
emit RUNNER_DIAG_EPOCH (date +%s)

set -l candidates \
    $HOME/github-runners/$repo_name \
    $HOME/actions-runner-$repo_name \
    $HOME/actions-runner

# Also discover shallow runner roots without relying on unmatched glob behavior.
if test -d "$HOME/github-runners"
    for root in (find "$HOME/github-runners" -mindepth 1 -maxdepth 1 -type d 2>/dev/null)
        if not contains -- "$root" $candidates
            set -a candidates "$root"
        end
    end
end
for root in (find "$HOME" -mindepth 1 -maxdepth 1 -type d -name 'actions-runner*' 2>/dev/null)
    if not contains -- "$root" $candidates
        set -a candidates "$root"
    end
end

for root in $candidates
    test -d "$root"; or continue
    test -x "$root/run.sh"; or continue
    set found 1
    emit RUNNER_DIAG_ROOT "$root"

    if test -f "$root/.runner"
        emit RUNNER_DIAG_RUNNER_CONFIG_PRESENT 1
        set -l agent_field (command grep -oE '"agentName"[[:space:]]*:[[:space:]]*"[^"]+"' "$root/.runner" 2>/dev/null | head -n 1)
        set -l github_field (command grep -oE '"gitHubUrl"[[:space:]]*:[[:space:]]*"[^"]+"' "$root/.runner" 2>/dev/null | head -n 1)
        emit RUNNER_DIAG_AGENT_FIELD (string replace -a ' ' '' -- "$agent_field")
        emit RUNNER_DIAG_GITHUB_FIELD (string replace -a ' ' '' -- "$github_field")
        if command grep -Fqi "$expected_repo" "$root/.runner" 2>/dev/null
            set config_matches 1
        end
    else
        emit RUNNER_DIAG_RUNNER_CONFIG_PRESENT 0
    end

    if test -f "$root/.service"
        set -l unit (string trim -- (cat "$root/.service" 2>/dev/null))
        emit RUNNER_DIAG_SERVICE_UNIT "$unit"
        if test -n "$unit"
            set service_known 1
            if command -q systemctl
                set -l active (systemctl is-active "$unit" 2>/dev/null; or true)
                set -l enabled (systemctl is-enabled "$unit" 2>/dev/null; or true)
                emit RUNNER_DIAG_SERVICE_ACTIVE "$active"
                emit RUNNER_DIAG_SERVICE_ENABLED "$enabled"
                if test "$active" = active
                    set service_active 1
                end
            end
        end
    else
        emit RUNNER_DIAG_SERVICE_FILE_PRESENT 0
    end

    if test -x "$root/svc.sh"
        emit RUNNER_DIAG_SVC_SH_PRESENT 1
    else
        emit RUNNER_DIAG_SVC_SH_PRESENT 0
    end

    if test -d "$root/_diag"
        set -l newest (command find "$root/_diag" -maxdepth 1 -type f -name 'Runner_*.log' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)
        if test -n "$newest"
            emit RUNNER_DIAG_NEWEST_LISTENER_LOG "$newest"
            emit RUNNER_DIAG_NEWEST_LISTENER_LOG_MTIME (stat -c %Y "$newest" 2>/dev/null; or echo unknown)
            # Print only high-value state lines; never dump tokens/credentials.
            command grep -E 'Listening for Jobs|Runner connect error|Runner listener exit|Session conflict|Disconnected|connect' "$newest" 2>/dev/null | tail -n 12 | string replace -r '^' 'RUNNER_DIAG_LOG='
        end
    end
end

set -l listener_tmp /tmp/isaac-radeon-runner-listener.$fish_pid
if pgrep -af 'Runner.Listener' >$listener_tmp 2>/dev/null
    set listener 1
    while read -l line
        emit RUNNER_DIAG_LISTENER_PROCESS "$line"
    end <$listener_tmp
end
rm -f $listener_tmp

set -l workers (pgrep -af 'Runner.Worker' 2>/dev/null; or true)
if test -n "$workers"
    for line in $workers
        emit RUNNER_DIAG_WORKER_PROCESS "$line"
    end
else
    emit RUNNER_DIAG_WORKER_PROCESS none
end

emit RUNNER_DIAG_ROOT_FOUND $found
emit RUNNER_DIAG_CONFIG_MATCHES_REPO $config_matches
emit RUNNER_DIAG_SERVICE_KNOWN $service_known
emit RUNNER_DIAG_SERVICE_ACTIVE_BOOL $service_active
emit RUNNER_DIAG_LISTENER_PRESENT $listener

set -l classification UNKNOWN
if test $found -eq 0
    set classification RUNNER_INSTALL_NOT_FOUND
else if test $config_matches -eq 0
    set classification RUNNER_REGISTRATION_UNCONFIRMED
else if test $service_known -eq 1; and test $service_active -eq 0; and test $listener -eq 0
    set classification RUNNER_SERVICE_INACTIVE
else if test $listener -eq 0
    set classification RUNNER_LISTENER_ABSENT
else if test $listener -eq 1
    set classification RUNNER_LOCAL_LISTENER_PRESENT
end

emit RUNNER_DIAG_CLASSIFICATION $classification

# Exit non-zero only when the local runner clearly cannot accept a job.
switch $classification
    case RUNNER_INSTALL_NOT_FOUND RUNNER_SERVICE_INACTIVE RUNNER_LISTENER_ABSENT
        exit 2
    case '*'
        exit 0
end
