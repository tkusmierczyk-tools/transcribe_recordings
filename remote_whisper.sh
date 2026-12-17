#!/usr/bin/env bash
# Run transcribe_recording.py with the Whisper backend on another machine (e.g. one
# with an NVIDIA GPU) over ssh, and bring the results back.
#
#   ./remote_whisper.sh --host gpu-box meeting.flac [transcribe_recording.py options]
#   REMOTE_HOST=gpu-box ./remote_whisper.sh meeting.flac --lang pl -o notes/meeting
#
# What it does:
#   1. copies the code there and sets up .venv with setup_env.sh, but only if it is
#      missing or setup_env.sh / requirements*.txt changed since the last setup,
#   2. shrinks the audio to 16 kHz mono FLAC here (what the script uses anyway) and
#      uploads it, unless an earlier failed run already left it there,
#   3. runs the transcription there (GPU if usable, else CPU), showing its progress,
#   4. brings back meeting.txt, meeting.words.json and meeting.log (the run's log),
#   5. deletes the results from the remote machine, and the uploaded audio too if the
#      run succeeded. After a failure the audio stays in DIR/uploads, so a rerun on the
#      same recording skips the upload; leftovers older than 30 days are deleted.
#
# Wrapper options (all other arguments go to transcribe_recording.py):
#   --host HOST          ssh destination: user@host or an alias from ~/.ssh/config
#                        (default: $REMOTE_HOST)
#   --remote-dir DIR     where the code and .venv live there, relative to the remote
#                        home directory (default: transcribe_remote)
#   --remote-python PY   Python used to create .venv there (default: python3)
#   --keep               keep the job's files on the remote machine
# Ports, keys etc. are best set in ~/.ssh/config; SSH_OPTS="-o Port=2222" also works.
# Needs ssh and ffmpeg here; ffmpeg, bash and Python 3 there.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "[remote_whisper] $*" >&2; }
die() { say "error: $*"; exit 2; }
usage() {
    sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'
    echo "transcribe_recording.py options:"
    python3 "$HERE/transcribe_recording.py" --help | sed -n '/^options:/,$p' | tail -n +2
}

HOST=${REMOTE_HOST:-}
RDIR=transcribe_remote
RPY=python3
KEEP=0
input="" out="" vocab=""
args=()                                   # passed on to transcribe_recording.py
while (($#)); do
    case $1 in
        --host|--remote-dir|--remote-python|-o|--output|--vocab|--backend|--lang|--whisper-model)
            (($# >= 2)) || die "$1 needs a value"
            opt=$1 val=$2; shift 2 ;;
        --*=*) opt=${1%%=*} val=${1#*=}; shift ;;
        *) opt=$1 val=""; shift ;;
    esac
    case $opt in
        --host) HOST=$val ;;
        --remote-dir) RDIR=$val ;;
        --remote-python) RPY=$val ;;
        --keep) KEEP=1 ;;
        -h|--help) usage; exit 0 ;;
        -o|--output) out=$val ;;
        --vocab) vocab=$val ;;
        --backend) [ "$val" = whisper ] ||
            die "this runs the whisper backend; use transcribe_recording.py directly for gemini" ;;
        --diarize|--smart) die "$opt is gemini-only" ;;
        --lang|--whisper-model) args+=("$opt" "$val") ;;
        -*) args+=("$opt${val:+=$val}") ;;
        *) [ -z "$input" ] || die "more than one input file: $input, $opt"; input=$opt ;;
    esac
done
[ -n "$HOST" ] || die "no remote host: use --host HOST or set REMOTE_HOST"
[ -n "$input" ] || die "no input file (see --help)"
[ -f "$input" ] || die "input file not found: $input"
[ -z "$vocab" ] || [ -f "$vocab" ] || die "vocabulary file not found: $vocab"
for tool in ssh scp ffmpeg sha256sum; do
    command -v "$tool" >/dev/null || die "$tool is not installed here"
done
out=${out:-${input%.*}}                   # local output stem, as the script would use
job=$(date +%Y%m%d-%H%M%S)-$$
jdir=$RDIR/jobs/$job
# named by the recording's contents, so a rerun on the same recording finds it
audio=$RDIR/uploads/$(sha256sum "$input" | cut -c1-16).flac

# one ssh connection (and at most one password prompt) for all the steps
ssh_opts=(-o ControlMaster=auto -o "ControlPath=${TMPDIR:-/tmp}/remote_whisper-%C"
          -o ControlPersist=60)
# shellcheck disable=SC2206  # SSH_OPTS is meant to be split into words
ssh_opts+=(${SSH_OPTS:-})
rsh() { ssh -n "${ssh_opts[@]}" "$HOST" "$@"; }
rcp() { scp "${ssh_opts[@]}" "$@"; }

tmp=$(mktemp -d)
created=0
cleanup() {                               # also runs on errors and Ctrl-C
    rm -rf "$tmp"
    if ((created && !KEEP)); then
        rsh "rm -rf $(printf %q "$jdir")" 2>/dev/null || say "could not delete $HOST:$jdir"
    fi
    ssh "${ssh_opts[@]}" -O exit "$HOST" 2>/dev/null || true
}
trap cleanup EXIT

upload=("$tmp/run.sh")
if [ -n "$vocab" ]; then
    cp "$vocab" "$tmp/vocab.txt"
    upload+=("$tmp/vocab.txt")
    args+=(--vocab vocab.txt)
fi

# the job, as a script run with bash there: quoting doesn't depend on the remote shell
{
    echo 'set -eo pipefail'
    printf 'cd %q\n' "$RDIR"
    printf 'RPY=%q JOB=%q AUDIO=%q\n' "$RPY" "$job" "${audio#"$RDIR"/}"
    printf 'ARGS=('; ((${#args[@]})) && printf '%q ' "${args[@]}"; echo ')'
    cat <<'EOF'
say() { echo "[remote] $*" >&2; }
# set up .venv unless it works and the setup files haven't changed since the last setup
stamp=$(cat setup_env.sh requirements.txt requirements-gpu.txt | sha256sum | cut -d' ' -f1)
if [ "$(cat .venv/.setup-stamp 2>/dev/null)" = "$stamp" ] &&
        .venv/bin/python -c "import faster_whisper" 2>/dev/null; then
    say "environment is up to date"
else
    say "setting up the environment with setup_env.sh"
    PYTHON=$RPY bash ./setup_env.sh >&2
    echo "$stamp" > .venv/.setup-stamp
fi
source .venv/bin/activate          # also puts the GPU libraries on LD_LIBRARY_PATH
if gpus=$(nvidia-smi -L 2>/dev/null); then
    say "GPU: $gpus"
else
    say "no NVIDIA GPU found: whisper will run on the CPU"
fi
cd "jobs/$JOB"
status=0
python ../../transcribe_recording.py "../../$AUDIO" -o audio --backend whisper "${ARGS[@]}" \
    2>&1 | tee audio.log >&2 || status=$?
exit $status
EOF
} > "$tmp/run.sh"

say "preparing $HOST:$jdir"
rsh "mkdir -p $(printf %q "$jdir") $(printf %q "$RDIR/uploads") &&
     find $(printf %q "$RDIR/uploads") -type f -mtime +30 -delete"
created=1
say "copying the code"
rcp -q "$HERE"/{transcribe_recording.py,setup_env.sh,requirements.txt,requirements-gpu.txt} \
    "$HOST:$RDIR/"
if rsh "test -s $(printf %q "$audio")"; then
    say "reusing the audio uploaded by an earlier run ($HOST:$audio)"
else
    say "shrinking $input to 16 kHz mono FLAC for the upload"
    ffmpeg -hide_banner -loglevel error -y -i "$input" -ac 1 -ar 16000 -c:a flac "$tmp/audio.flac"
    say "uploading the audio ($(du -h "$tmp/audio.flac" | cut -f1))"
    rcp "$tmp/audio.flac" "$HOST:$audio.part"     # renamed only once it is complete
    rsh "mv $(printf %q "$audio.part") $(printf %q "$audio")"
fi
rcp -q "${upload[@]}" "$HOST:$jdir/"
say "running on $HOST"
status=0
rsh "bash $(printf %q "$jdir/run.sh")" || status=$?

say "fetching the results"
rcp -q "$HOST:$jdir/audio.*" "$tmp/" 2>/dev/null || true
fetched=()
for ext in txt words.json log; do
    if [ -f "$tmp/audio.$ext" ]; then
        mkdir -p "$(dirname "$out")"
        mv "$tmp/audio.$ext" "$out.$ext"
        fetched+=("$out.$ext")
    fi
done
if ((${#fetched[@]})); then say "saved: ${fetched[*]}"; else say "no results came back"; fi
if ((status == 0 && ${#fetched[@]})); then
    ((KEEP)) || rsh "rm -f $(printf %q "$audio")" || say "could not delete $HOST:$audio"
else
    say "the uploaded audio stays at $HOST:$audio: a rerun on the same recording reuses it"
fi
((status == 0)) || say "the remote run exited with status $status"
exit "$status"
