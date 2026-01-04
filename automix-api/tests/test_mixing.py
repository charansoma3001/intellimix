import pytest
from app.core.mixer import AutomixEngine
import numpy as np
import soundfile as sf
import tempfile
import os


@pytest.fixture
def mixer():
    """Create a mixer instance for testing"""
    return AutomixEngine(sample_rate=22050, crossfade_duration=2.0)


@pytest.fixture
def sample_audio_file():
    """Create a simple test audio file"""
    sr = 22050
    duration = 10  # seconds
    frequency = 440  # A4 note
    
    # Generate a simple sine wave with some variation
    t = np.linspace(0, duration, int(sr * duration))
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    # Add some beats by modulating amplitude
    beat_freq = 120 / 60  # 120 BPM = 2 Hz
    audio *= (0.7 + 0.3 * np.sin(2 * np.pi * beat_freq * t))
    
    # Save to temp file
    temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(temp_file.name, audio, sr)
    
    yield temp_file.name
    
    # Cleanup
    if os.path.exists(temp_file.name):
        os.remove(temp_file.name)


def test_detect_beats(mixer, sample_audio_file):
    """Test beat detection returns sensible values"""
    beats, tempo, audio = mixer.detect_beats(sample_audio_file)
    
    # Check that we got some beats
    assert len(beats) > 0, "Should detect at least one beat"
    
    # Tempo should be in reasonable range
    assert 60 <= tempo <= 200, f"Tempo {tempo} BPM is out of reasonable range"
    
    # Beats should be in ascending order
    assert np.all(np.diff(beats) > 0), "Beats should be in ascending order"
    
    # Audio should not be empty
    assert len(audio) > 0, "Audio should not be empty"


def test_time_stretch(mixer):
    """Test time stretching functionality"""
    # Create simple audio
    sr = 22050
    t = np.linspace(0, 1, sr)
    audio = np.sin(2 * np.pi * 440 * t)
    
    # Stretch from 120 BPM to 100 BPM (should slow down)
    stretched = mixer.time_stretch_audio(audio, 120, 100)
    
    # Stretched audio should be longer
    assert len(stretched) > len(audio), "Slowed down audio should be longer"


def test_crossfade_audio(mixer):
    """Test crossfade functionality"""
    sr = 22050
    duration = 5
    
    # Create two different tones
    t = np.linspace(0, duration, int(sr * duration))
    audio1 = 0.5 * np.sin(2 * np.pi * 440 * t)  # A4
    audio2 = 0.5 * np.sin(2 * np.pi * 523 * t)  # C5
    
    # Mix them
    mix_point_1 = int(len(audio1) * 0.5)
    mix_point_2 = int(len(audio2) * 0.2)
    
    result = mixer.crossfade_audio(audio1, audio2, mix_point_1, mix_point_2)
    
    # Result should exist and have content
    assert len(result) > 0, "Mix should produce output"
    
    # Should be shorter than concatenation
    assert len(result) < len(audio1) + len(audio2), "Mix should overlap, not concatenate"


def test_get_track_info(mixer, sample_audio_file):
    """Test track info extraction"""
    info = mixer.get_track_info(sample_audio_file)
    
    # Check all expected fields are present
    assert "duration_seconds" in info
    assert "channels" in info
    assert "sample_rate" in info
    assert "file_size_bytes" in info
    
    # Check values are sensible
    assert info["duration_seconds"] > 0
    assert info["channels"] > 0
    assert info["sample_rate"] > 0
    assert info["file_size_bytes"] > 0


def test_mix_two_tracks(mixer, sample_audio_file):
    """Test complete mixing of two tracks"""
    # Create second audio file
    sr = 22050
    duration = 10
    t = np.linspace(0, duration, int(sr * duration))
    audio2 = 0.3 * np.sin(2 * np.pi * 523 * t)  # Different frequency
    
    # Add beats
    beat_freq = 130 / 60  # 130 BPM
    audio2 *= (0.7 + 0.3 * np.sin(2 * np.pi * beat_freq * t))
    
    temp_file2 = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(temp_file2.name, audio2, sr)
    
    # Mix the tracks
    output_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    
    try:
        result_path = mixer.mix_two_tracks(
            sample_audio_file,
            temp_file2.name,
            output_file.name,
            tempo_match=True
        )
        
        # Check output exists
        assert os.path.exists(result_path), "Output file should exist"
        
        # Check we can load it
        mixed_audio, sr_out = sf.read(result_path)
        assert len(mixed_audio) > 0, "Mixed audio should have content"
        assert sr_out == mixer.sample_rate, "Sample rate should match"
        
    finally:
        # Cleanup
        for f in [temp_file2.name, output_file.name]:
            if os.path.exists(f):
                os.remove(f)
