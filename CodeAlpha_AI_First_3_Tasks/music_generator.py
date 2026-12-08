
import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MIDI_DIR = BASE_DIR / "data" / "midi"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "music_lstm.keras"
MAPPING_PATH = MODEL_DIR / "pitch_mapping.json"
SEQUENCE_LENGTH = 50

def _music_dependencies():
    try:
        import numpy as np
        from music21 import converter, instrument, note, chord, stream, tempo
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "Music task dependencies are missing. Install them with: "
            "pip install music21 tensorflow"
        ) from exc
    return np, converter, instrument, note, chord, stream, tempo, tf

def model_status():
    if MODEL_PATH.exists() and MAPPING_PATH.exists():
        return "Trained LSTM model is available."
    return "No trained model yet. Upload MIDI files and train the model first."

def _extract_pitch_sequences(paths):
    np, converter, instrument, note, chord, stream, tempo, tf = _music_dependencies()
    sequences = []
    for midi_path in paths:
        parsed = converter.parse(str(midi_path))
        parts = instrument.partitionByInstrument(parsed)
        elements = parts.parts[0].recurse() if parts and parts.parts else parsed.flat.notes
        pitches = []
        for element in elements:
            if isinstance(element, note.Note):
                pitches.append(int(element.pitch.midi))
            elif isinstance(element, chord.Chord):
                pitches.append(int(element.root().midi))
        if len(pitches) > SEQUENCE_LENGTH:
            sequences.append(pitches)
    if not sequences:
        raise ValueError(
            "No usable note sequences found. Provide valid MIDI files containing "
            "more than 50 notes."
        )
    return sequences

def train_from_uploaded_midis(uploaded_files, epochs=20):
    np, converter, instrument, note, chord, stream, tempo, tf = _music_dependencies()
    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for index, source in enumerate(uploaded_files):
        suffix = Path(source).suffix.lower()
        if suffix not in {".mid", ".midi"}:
            continue
        destination = MIDI_DIR / f"uploaded_{index}{suffix}"
        shutil.copy2(source, destination)
        saved_paths.append(destination)

    if not saved_paths:
        raise ValueError("No .mid or .midi files were uploaded.")

    sequences = _extract_pitch_sequences(saved_paths)
    all_pitches = sorted({pitch for sequence in sequences for pitch in sequence})
    pitch_to_int = {pitch: index for index, pitch in enumerate(all_pitches)}
    int_to_pitch = {str(index): pitch for pitch, index in pitch_to_int.items()}

    network_inputs, network_outputs = [], []
    for sequence in sequences:
        encoded = [pitch_to_int[pitch] for pitch in sequence]
        for start in range(0, len(encoded) - SEQUENCE_LENGTH):
            network_inputs.append(encoded[start:start + SEQUENCE_LENGTH])
            network_outputs.append(encoded[start + SEQUENCE_LENGTH])

    if not network_inputs:
        raise ValueError("Not enough notes to create training sequences.")

    X = np.asarray(network_inputs, dtype=np.int32)
    y = tf.keras.utils.to_categorical(network_outputs, num_classes=len(all_pitches))

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQUENCE_LENGTH,)),
        tf.keras.layers.Embedding(len(all_pitches), 128),
        tf.keras.layers.LSTM(256, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(128),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(len(all_pitches), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=int(epochs), batch_size=64, validation_split=0.1, verbose=1)
    model.save(MODEL_PATH)
    with MAPPING_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {"pitch_to_int": pitch_to_int, "int_to_pitch": int_to_pitch,
             "sequence_length": SEQUENCE_LENGTH},
            file, indent=2
        )
    return (
        f"Training complete. MIDI files used: {len(saved_paths)}; "
        f"training sequences: {len(X)}; unique pitches: {len(all_pitches)}. "
        f"Model saved to {MODEL_PATH.relative_to(BASE_DIR)}."
    )

def generate_midi(seed_text="", number_of_notes=80, temperature=0.8):
    np, converter, instrument, note, chord, stream, tempo, tf = _music_dependencies()
    if not MODEL_PATH.exists() or not MAPPING_PATH.exists():
        raise RuntimeError("Train the LSTM model first by uploading MIDI dataset files.")
    with MAPPING_PATH.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    pitch_to_int = {int(k): int(v) for k, v in mapping["pitch_to_int"].items()}
    int_to_pitch = {int(k): int(v) for k, v in mapping["int_to_pitch"].items()}
    model = tf.keras.models.load_model(MODEL_PATH)

    seed = []
    if seed_text.strip():
        for item in seed_text.split(","):
            pitch = int(item.strip())
            if pitch in pitch_to_int:
                seed.append(pitch_to_int[pitch])
    if len(seed) < SEQUENCE_LENGTH:
        fallback = list(pitch_to_int.values())
        if not fallback:
            raise RuntimeError("The saved pitch vocabulary is empty.")
        seed = (seed + fallback * (SEQUENCE_LENGTH + 1))[:SEQUENCE_LENGTH]
    else:
        seed = seed[-SEQUENCE_LENGTH:]

    generated = []
    for _ in range(int(number_of_notes)):
        x = np.asarray(seed[-SEQUENCE_LENGTH:], dtype=np.int32).reshape(1, -1)
        probabilities = model.predict(x, verbose=0)[0]
        probabilities = np.log(probabilities + 1e-8) / max(float(temperature), 0.05)
        probabilities = np.exp(probabilities - np.max(probabilities))
        probabilities = probabilities / probabilities.sum()
        next_index = int(np.random.choice(len(probabilities), p=probabilities))
        seed.append(next_index)
        generated.append(int_to_pitch[next_index])

    output = stream.Stream()
    output.append(tempo.MetronomeMark(number=110))
    output.append(instrument.Piano())
    for pitch in generated:
        output.append(note.Note(pitch, quarterLength=0.5))
    output_path = BASE_DIR / "generated_music.mid"
    output.write("midi", fp=str(output_path))
    return str(output_path)
