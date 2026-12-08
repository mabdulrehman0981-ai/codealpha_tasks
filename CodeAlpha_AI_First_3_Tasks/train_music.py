
"""Optional command-line training helper.

Place MIDI files in data/midi/ and run: python train_music.py
"""
from pathlib import Path
from music_generator import train_from_uploaded_midis, MIDI_DIR

if __name__ == "__main__":
    files = [str(path) for path in MIDI_DIR.glob("*.mid")]
    files += [str(path) for path in MIDI_DIR.glob("*.midi")]
    if not files:
        raise SystemExit("Add .mid or .midi training files to data/midi/ first.")
    print(train_from_uploaded_midis(files))
