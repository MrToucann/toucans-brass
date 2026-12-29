#!/usr/bin/env bash
# Converts audio files to 48 kHz mono 16-bit WAV and installs them as numbered sound variants.
set -euo pipefail

dest="${PERSISTENT_BRASS_SOUNDS:-$HOME/.local/share/PengVIn/mods/.pengvin/data/persistent-brass/sounds}"
surfaces='concrete|metal|wood|dirt|soft|water|cabin'
slots="^(brass_($surfaces)|(brass_small|brass_large|hull)(_($surfaces))?|shell_hull)\$"

usage() {
    cat >&2 <<USAGE
usage: ${0##*/} <slot> <file.mp3|wav|ogg|flac>...
slots: brass_<surface>, brass_small[_<surface>], brass_large[_<surface>],
       hull[_<surface>], shell_hull
surfaces: ${surfaces//|/ }
USAGE
    exit 2
}

(( $# >= 2 )) || usage
slot=$1
shift
[[ $slot =~ $slots ]] || { echo "unknown slot: $slot" >&2; usage; }
command -v ffmpeg >/dev/null || { echo "ffmpeg not found" >&2; exit 1; }
for src in "$@"; do
    [[ -f $src ]] || { echo "not a file: $src" >&2; exit 1; }
    case ${src,,} in
        *.mp3 | *.wav | *.ogg | *.flac) ;;
        *) echo "unsupported type: $src" >&2; exit 1 ;;
    esac
done

mkdir -p -- "$dest"
tmp=$(mktemp --suffix=.wav -p "$dest" .convert-XXXXXX)
trap 'rm -f -- "$tmp"' EXIT

for src in "$@"; do
    out=
    for n in {1..9}; do
        [[ -e $dest/${slot}_$n.wav ]] || { out=$dest/${slot}_$n.wav; break; }
    done
    [[ -n $out ]] || { echo "slot $slot is full (_1.._9); remove a file in $dest first" >&2; exit 1; }
    ffmpeg -nostdin -v error -y -i "file:$src" -map 0:a:0 -ac 1 -ar 48000 -c:a pcm_s16le \
        -map_metadata -1 -f wav "file:$tmp"
    # The mod rejects files over 4 MiB.
    (( $(stat -c %s -- "$tmp") <= 4 << 20 )) || { echo "too long (over about 40 s): $src" >&2; exit 1; }
    cp -- "$tmp" "$out"
    echo "$src -> $out"
done
