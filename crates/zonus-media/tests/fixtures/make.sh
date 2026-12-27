#!/bin/sh
# The import fixtures, made once on macOS with afconvert (the system's own encoders) and committed.
# tone.wav: 0.5 s, 44.1 kHz, 16-bit stereo; left 0.5 sin 440 Hz, right 0.25 sin 1 kHz.
# Re-running this rewrites them; the tests compare decodes against tone.wav, not against bytes.
set -e
cd "$(dirname "$0")"
python3 -I - <<'PY'
import math, struct
rate, n = 44100, 22050
frames = b"".join(
    struct.pack("<hh",
                round(0.5 * math.sin(2 * math.pi * 440 * i / rate) * 32767),
                round(0.25 * math.sin(2 * math.pi * 1000 * i / rate) * 32767))
    for i in range(n))
fmt = struct.pack("<HHIIHH", 1, 2, rate, rate * 4, 4, 16)
body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(frames)) + frames
open("tone.wav", "wb").write(b"RIFF" + struct.pack("<I", len(body)) + body)
PY
afconvert -f AIFF -d BEI16 tone.wav tone.aiff
afconvert -f flac -d flac tone.wav tone.flac
afconvert -f m4af -d alac tone.wav tone-alac.m4a
afconvert -f m4af -d aac -b 128000 tone.wav tone-aac.m4a
