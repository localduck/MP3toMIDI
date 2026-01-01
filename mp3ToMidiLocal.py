import os
from pathlib import Path
import subprocess
import librosa
import numpy as np
import pretty_midi
from scipy.signal import butter, sosfilt

# 44000\44100\44400
SAMPLE_RATE = 44100

# FIND: mp3 WITHOUT: midi
mp3_files = [f for f in Path(".").glob("*.mp3") if not Path(f.stem + ".mid").exists()]

if not mp3_files:
    print("Count of MP3: 0.")
    exit(0)

# Split audio with Demucs
def separate_audio_with_demucs(input_file):
    print(f"\n[1/3] Split audio file: {input_file}")
    result = subprocess.run(["demucs", "--two-stems", "other", str(input_file)], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Split problem -- {input_file}:\n{result.stderr}")
        return None

    # Demucs path and folders
    demucs_output_dir = Path("separated/htdemucs")  # Demucs path
    subfolder = demucs_output_dir / Path(input_file).stem
    if not subfolder.exists():
        print("Problem: result folder is not exist.")
        return None

    instrumental = subfolder / "other.wav"
    if not instrumental.exists():
        instrumental = subfolder / "no_vocals.wav"

    return instrumental if instrumental.exists() else None

def bandpass_filter(y, sr, lowcut=50, highcut=5000):
    """Piano filters."""
    sos = butter(10, [lowcut, highcut], btype='band', fs=sr, output='sos')
    return sosfilt(sos, y)

def normalize_audio(y):
    """Normalize audio"""
    return y / np.max(np.abs(y))

# Convertation WAV to MIDI
def audio_to_midi(wav_path, midi_path):
    print(f"[2/3] Convertation: {wav_path.name} to {midi_path.name}")
    try:
        y, sr = librosa.load(wav_path, sr=SAMPLE_RATE)

        y = bandpass_filter(y, sr)
        y = normalize_audio(y)

        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

        midi_data = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(program=0)

        for t, pitch_column in enumerate(pitches.T):
            index = np.argmax(pitch_column)
            freq = pitch_column[index]
            if freq > 0:
                midi_pitch = int(librosa.hz_to_midi(freq))
                if 0 <= midi_pitch <= 127:
                    velocity = int(np.clip(magnitudes[index, t] * 180, 1, 127))
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=midi_pitch,
                        start=t * 0.1,
                        end=(t + 1) * 0.1,
                    )
                    piano.notes.append(note)

        midi_data.instruments.append(piano)
        midi_data.write(midi_path)
        print(f"[3/3] MIDI saved: {midi_path}")

    except Exception as e:
        print(f"Error exception: {wav_path}: {e}")

# main()
for mp3 in mp3_files:
    wav_file = separate_audio_with_demucs(mp3)
    if wav_file:
        midi_path = Path(mp3.stem + ".mid")
        audio_to_midi(wav_file, midi_path)
    else:
        print(f"{mp3} Drop.")
