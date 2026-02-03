import librosa
import soundfile as sf
from pydub import AudioSegment
import numpy as np
import tempfile
import os
from pathlib import Path
from typing import Optional, List, Tuple
import logging
import pyloudnorm as pyln
import essentia.standard as es

logger = logging.getLogger(__name__)


class AutomixEngine:
    """Audio mixing engine using librosa for beat detection and matching"""
    
    def __init__(
        self, 
        sample_rate: int = 44100, 
        crossfade_duration: float = 3.0,
        use_dynamic_crossfade: bool = True
    ):
        """
        Initialize the automix engine.
        
        Args:
            sample_rate: Sample rate for audio processing (Hz)
            crossfade_duration: Default crossfade duration in seconds (default 3s = ~6 beats at 120 BPM)
            use_dynamic_crossfade: Automatically adjust crossfade duration based on energy (default True)
        """
        self.sample_rate = sample_rate
        self.crossfade_duration = crossfade_duration
        self.use_dynamic_crossfade = use_dynamic_crossfade
        logger.info(f"AutomixEngine initialized (sr={sample_rate}, crossfade={crossfade_duration}s, dynamic={use_dynamic_crossfade})")
    
    def detect_beats(self, audio_path: str) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Detect beats and estimate tempo of an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (beat_frames, tempo_bpm, audio_samples)
        """
        logger.info(f"Detecting beats in {audio_path}")
        
        # Load audio file
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        # Estimate tempo and beat frames
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        
        # Convert tempo from scalar to float if needed
        if hasattr(tempo, '__iter__'):
            tempo = float(tempo[0])
        else:
            tempo = float(tempo)
        
        # CRITICAL: librosa returns beat frames in hop_length units (default 512 samples)
        # We need to convert them to actual audio sample positions
        beat_samples = librosa.frames_to_samples(beat_frames)
        
        logger.info(f"Detected tempo: {tempo:.2f} BPM, {len(beat_samples)} beats")
        
        return beat_samples, tempo, y
    
    def time_stretch_audio(
        self, 
        audio: np.ndarray, 
        source_tempo: float, 
        target_tempo: float
    ) -> np.ndarray:
        """
        Time-stretch audio to match target tempo.
        
        Args:
            audio: Audio samples
            source_tempo: Original tempo in BPM
            target_tempo: Target tempo in BPM
            
        Returns:
            Time-stretched audio samples
        """
        if abs(source_tempo - target_tempo) < 1.0:
            logger.info("Tempos are similar, no stretching needed")
            return audio
        
        # Rate for librosa is inverse: target_tempo/source_tempo
        # If source is faster (e.g., 130 BPM) and target is slower (120 BPM)
        # We need to slow down, so rate > 1 (130/120 = 1.083)
        rate = target_tempo / source_tempo
        logger.info(f"Time-stretching: {source_tempo:.1f} -> {target_tempo:.1f} BPM (rate={rate:.3f})")
        
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        return stretched
    
    def normalize_loudness(
        self, 
        audio: np.ndarray, 
        target_lufs: float = -14.0
    ) -> np.ndarray:
        """
        Normalize audio to target LUFS (Loudness Units Full Scale).
        
        This prevents volume jumps between tracks by ensuring consistent perceived loudness.
        -14 LUFS is the standard for streaming services (Spotify, Apple Music, YouTube).
        
        Args:
            audio: Audio samples
            target_lufs: Target loudness in LUFS (default -14.0 for streaming)
        
        Returns:
            Normalized audio with consistent loudness
        """
        try:
            # Create loudness meter
            meter = pyln.Meter(self.sample_rate)
            
            # Measure current loudness
            current_lufs = meter.integrated_loudness(audio)
            
            # Normalize to target loudness
            loudness_normalized = pyln.normalize.loudness(audio, current_lufs, target_lufs)
            
            logger.info(f"Loudness normalized: {current_lufs:.1f} LUFS → {target_lufs:.1f} LUFS")
            
            return loudness_normalized
            
        except ValueError as e:
            # Audio might be silence or very quiet
            logger.warning(f"Could not normalize loudness: {e}. Returning original audio.")
            return audio
    
    def detect_key(self, audio_path: str) -> dict:
        """
        Detect musical key using Essentia.
        
        Returns:
            dict: {
                'key': str,           # e.g., 'A', 'C#'
                'scale': str,         # 'major' or 'minor'
                'camelot': str,       # e.g., '11B', '7A'
                'confidence': float   # 0.0 to 1.0
            }
        """
        try:
            # Load audio (Essentia expects mono)
            loader = es.MonoLoader(filename=audio_path, sampleRate=self.sample_rate)
            audio = loader()
            
            # Detect key using Essentia's KeyExtractor
            key_extractor = es.KeyExtractor()
            key, scale, strength = key_extractor(audio)
            
            # Convert to Camelot notation for easier harmonic mixing
            camelot = self._key_to_camelot(key, scale)
            
            logger.info(f"Detected key: {key} {scale} ({camelot}) - confidence: {strength:.2f}")
            
            return {
                'key': key,
                'scale': scale,
                'camelot': camelot,
                'confidence': float(strength)
            }
            
        except Exception as e:
            logger.warning(f"Key detection failed: {e}")
            return {
                'key': 'Unknown',
                'scale': 'unknown',
                'camelot': '?',
                'confidence': 0.0
            }
    
    def _key_to_camelot(self, key: str, scale: str) -> str:
        """Convert key notation to Camelot wheel for harmonic mixing"""
        camelot_map = {
            # Major keys (B suffix)
            ('C', 'major'): '8B',
            ('C#', 'major'): '3B',
            ('D', 'major'): '10B',
            ('D#', 'major'): '5B',
            ('E', 'major'): '12B',
            ('F', 'major'): '7B',
            ('F#', 'major'): '2B',
            ('G', 'major'): '9B',
            ('G#', 'major'): '4B',
            ('A', 'major'): '11B',
            ('A#', 'major'): '6B',
            ('B', 'major'): '1B',
            # Minor keys (A suffix)
            ('C', 'minor'): '5A',
            ('C#', 'minor'): '12A',
            ('D', 'minor'): '7A',
            ('D#', 'minor'): '2A',
            ('E', 'minor'): '9A',
            ('F', 'minor'): '4A',
            ('F#', 'minor'): '11A',
            ('G', 'minor'): '6A',
            ('G#', 'minor'): '1A',
            ('A', 'minor'): '8A',
            ('A#', 'minor'): '3A',
            ('B', 'minor'): '10A',
        }
        return camelot_map.get((key, scale), 'Unknown')
    
    def check_harmonic_compatibility(self, key1: dict, key2: dict) -> dict:
        """
        Check if two keys are harmonically compatible using Camelot wheel.
        
        Compatible transitions on Camelot wheel:
        - Same key (perfect match)
        - Adjacent numbers (±1) with same letter (e.g., 8B → 9B)
        - Same number, different letter (relative major/minor, e.g., 8B ← 8A)
        
        Args:
            key1: First track's key info from detect_key()
            key2: Second track's key info from detect_key()
            
        Returns:
            dict: {
                'compatible': bool,
                'reason': str,
                'compatibility_score': float  # 0.0-1.0
            }
        """
        camelot1 = key1['camelot']
        camelot2 = key2['camelot']
        
        # Handle unknown keys
        if camelot1 == 'Unknown' or camelot2 == 'Unknown' or camelot1 == '?' or camelot2 == '?':
            return {
                'compatible': True,  # Don't block if we can't detect
                'reason': 'Unknown key - cannot verify compatibility',
                'compatibility_score': 0.5
            }
        
        # Extract number and letter from Camelot notation
        try:
            num1 = int(camelot1[:-1])
            letter1 = camelot1[-1]
            num2 = int(camelot2[:-1])
            letter2 = camelot2[-1]
        except (ValueError, IndexError):
            return {
                'compatible': True,
                'reason': 'Invalid Camelot notation',
                'compatibility_score': 0.5
            }
        
        # Check compatibility rules
        if camelot1 == camelot2:
            return {
                'compatible': True,
                'reason': f'Perfect match: both in {key1["key"]} {key1["scale"]}',
                'compatibility_score': 1.0
            }
        
        # Same letter, adjacent numbers (energy boost/drop transition)
        if letter1 == letter2:
            distance = abs(num1 - num2)
            # Handle wrap-around (12 → 1)
            if distance > 6:
                distance = 12 - distance
            
            if distance == 1:
                return {
                    'compatible': True,
                    'reason': f'Adjacent on Camelot wheel (+1 energy shift): {camelot1} → {camelot2}',
                    'compatibility_score': 0.9
                }
        
        # Same number, different letter (relative major/minor)
        if num1 == num2 and letter1 != letter2:
            return {
                'compatible': True,
                'reason': f'Relative major/minor: {key1["key"]} {key1["scale"]} ↔ {key2["key"]} {key2["scale"]}',
                'compatibility_score': 0.85
            }
        
        # Not compatible - keys will clash
        return {
            'compatible': False,
            'reason': f'⚠️  Key clash: {key1["key"]} {key1["scale"]} ({camelot1}) vs {key2["key"]} {key2["scale"]} ({camelot2})',
            'compatibility_score': 0.3
        }
    
    def select_transition_mode(
        self,
        tempo1: float,
        tempo2: float,
        compatibility: dict,
        track1_path: str = None,
        track2_path: str = None
    ) -> str:
        """
        Select the appropriate transition mode (Apple Music style).
        
        Modes:
        - 'beatmatch': Bidirectional tempo ramping (Electronic, Pop, Hip-Hop)
        - 'crossfade': Simple volume fade, no time-stretching (Rock, Jazz, Classical, tempo clash)
        - 'gapless': 0ms gap (Live albums, same artist)
        
        Args:
            tempo1: First track tempo in BPM
            tempo2: Second track tempo in BPM
            compatibility: Harmonic compatibility result from check_harmonic_compatibility
            track1_path: Optional path to track 1 (for future artist/genre detection)
            track2_path: Optional path to track 2 (for future artist/genre detection)
            
        Returns:
            Transition mode: 'beatmatch', 'crossfade', or 'gapless'
        """
        tempo_diff = abs(tempo1 - tempo2)
        
        # Rule 1: Large tempo difference (>20 BPM) → Simple crossfade
        # Time-stretching sounds unnatural at this range
        if tempo_diff > 20.0:
            logger.info(f"📊 Transition mode: SIMPLE CROSSFADE (tempo diff {tempo_diff:.1f} BPM > 20)")
            return 'crossfade'
        
        # Rule 2: Severe key clash with low compatibility → Shorter crossfade
        # Still use crossfade but we'll make it shorter
        if not compatibility['compatible'] and compatibility['compatibility_score'] < 0.4:
            logger.info(f"🎵 Transition mode: SIMPLE CROSSFADE (severe key clash: score {compatibility['compatibility_score']:.2f})")
            return 'crossfade'
        
        # Rule 3: Very close tempos (<3 BPM) and same key → Could use gapless
        # But for now, we'll still use beatmatch for consistency
        # Future: Detect if tracks are from same album/artist
        if tempo_diff < 3.0 and compatibility['compatible'] and compatibility['compatibility_score'] > 0.95:
            logger.info(f"🎯 Transition mode: BEAT MATCH (near-identical tempo & key)")
            return 'beatmatch'
        
        # Rule 4: Default to beat-matching for compatible tracks
        # This is the "DJ mode" for Electronic, Pop, Hip-Hop
        logger.info(f"🎧 Transition mode: BEAT MATCH (tempo diff {tempo_diff:.1f} BPM, key compatibility {compatibility['compatibility_score']:.2f})")
        return 'beatmatch'
    
    def detect_intro_outro(
        self, 
        audio: np.ndarray, 
        beats: np.ndarray
    ) -> dict:
        """
        Detect intro and outro sections using energy analysis.
        
        Strategy:
        - Intro: Low energy at start, finds first significant energy peak
        - Outro: Decreasing energy at end, or sustained low energy
        
        Args:
            audio: Audio samples
            beats: Beat positions in samples
            
        Returns:
            dict: {
                'intro_end_sample': int,
                'intro_duration_sec': float,
                'outro_start_sample': int,
                'outro_duration_sec': float
            }
        """
        from scipy.ndimage import gaussian_filter1d
        
        # Calculate RMS energy in overlapping windows
        hop_length = 512
        rms = librosa.feature.rms(y=audio, hop_length=hop_length)[0]
        
        # Smooth energy curve to reduce noise
        energy_smooth = gaussian_filter1d(rms, sigma=10)
        
        # === INTRO DETECTION ===
        # Find where energy first exceeds a threshold (song actually starts)
        energy_threshold = np.percentile(energy_smooth, 30)  # Bottom 30% is "quiet"
        max_energy = np.max(energy_smooth)
        
        # Look for first sustained increase above threshold
        intro_threshold = energy_threshold + (max_energy - energy_threshold) * 0.3
        
        # Find first point where energy stays high for at least 2 seconds
        window_frames = int(2.0 * self.sample_rate / hop_length)  # 2 seconds
        intro_end_idx = 0
        
        for i in range(len(energy_smooth) - window_frames):
            if np.mean(energy_smooth[i:i+window_frames]) > intro_threshold:
                intro_end_idx = i
                break
        
        intro_end_frame = librosa.frames_to_samples(intro_end_idx, hop_length=hop_length)
        
        # === OUTRO DETECTION (FIXED) ===
        # Search from 50% point onwards (was 70%) to allow for earlier mix points
        search_start_idx = int(len(energy_smooth) * 0.50)
        
        # Outro is defined as energy dropping below 40% of max
        outro_threshold = max_energy * 0.4
        
        # Default to end if no drop found
        outro_start_idx = len(energy_smooth) - 1
        
        # Find where energy drops and STAYS low
        for i in range(search_start_idx, len(energy_smooth) - window_frames):
            current_window_energy = np.mean(energy_smooth[i:i+window_frames])
            
            # Check if energy drops below threshold
            if current_window_energy < outro_threshold:
                # Double check: ensure it stays low for a longer period (e.g. 5 seconds)
                # This prevents triggering on a short breakdown/bridge
                long_window = int(5.0 * self.sample_rate / hop_length)
                future_energy = np.mean(energy_smooth[i : min(i+long_window, len(energy_smooth))])
                
                if future_energy < outro_threshold:
                    outro_start_idx = i
                    break
        
        outro_start_frame = librosa.frames_to_samples(outro_start_idx, hop_length=hop_length)
        
        # Ensure outro doesn't start before 50% of track (prevent false positives in first half)
        min_outro_start = int(len(audio) * 0.50)
        outro_start_frame = max(outro_start_frame, min_outro_start)
        
        intro_duration = intro_end_frame / self.sample_rate
        outro_duration = (len(audio) - outro_start_frame) / self.sample_rate
        
        logger.info(f"Structure: intro ends at {intro_duration:.1f}s, outro starts at {outro_start_frame/self.sample_rate:.1f}s")
        
        return {
            'intro_end_sample': intro_end_frame,
            'intro_duration_sec': intro_duration,
            'outro_start_sample': outro_start_frame,
            'outro_duration_sec': outro_duration
        }
    
    def detect_spectral_changes(
        self,
        audio: np.ndarray,
        beats: np.ndarray,
        threshold_percentile: float = 85
    ) -> np.ndarray:
        """
        Detect significant spectral changes (breakpoints) in audio.
        
        These indicate transitions between song sections (verse → chorus, breakdown, etc.)
        Uses spectral flux: the change in spectral content between frames.
        
        Args:
            audio: Audio samples
            beats: Beat positions in samples
            threshold_percentile: Percentile for identifying significant changes (default 85)
            
        Returns:
            Array of sample positions where significant spectral changes occur
        """
        # Compute spectral centroid and spectral flux
        hop_length = 512
        
        # Spectral centroid (brightness/timbre)
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate, hop_length=hop_length)[0]
        
        # Spectral flux (change in spectrum)
        # Compute STFT
        stft = np.abs(librosa.stft(audio, hop_length=hop_length))
        
        # Spectral flux is the difference between consecutive frames
        spectral_flux = np.sqrt(np.sum(np.diff(stft, axis=1)**2, axis=0))
        
        # Smooth the flux to reduce noise
        from scipy.ndimage import gaussian_filter1d
        spectral_flux_smooth = gaussian_filter1d(spectral_flux, sigma=5)
        
        # Find peaks in spectral flux (significant changes)
        threshold = np.percentile(spectral_flux_smooth, threshold_percentile)
        
        # Find frames where flux exceeds threshold
        change_frames_idx = np.where(spectral_flux_smooth > threshold)[0]
        
        # Convert to sample positions
        change_samples = librosa.frames_to_samples(change_frames_idx, hop_length=hop_length)
        
        # Filter out changes that are too close together (< 4 seconds apart)
        min_distance_samples = int(4.0 * self.sample_rate)
        filtered_changes = []
        
        if len(change_samples) > 0:
            filtered_changes.append(change_samples[0])
            for sample in change_samples[1:]:
                if sample - filtered_changes[-1] > min_distance_samples:
                    filtered_changes.append(sample)
        
        change_samples = np.array(filtered_changes)
        
        logger.info(f"Detected {len(change_samples)} spectral breakpoints")
        
        return change_samples
    
    def calculate_optimal_crossfade_duration(
        self,
        audio1: np.ndarray,
        audio2: np.ndarray,
        tempo1: float,
        tempo2: float
    ) -> float:
        """
        Calculate optimal crossfade duration based on track energy.
        
        Strategy:
        - High-energy tracks (EDM, rock): Shorter crossfades (2-3 seconds / 4-6 beats)
        - Medium-energy tracks (pop, hip-hop): Standard crossfades (3-4 seconds / 6-8 beats)  
        - Low-energy tracks (ambient, chill): Longer crossfades (4-6 seconds / 8-12 beats)
        
        Args:
            audio1: First track audio samples
            audio2: Second track audio samples
            tempo1: First track tempo in BPM
            tempo2: Second track tempo in BPM
            
        Returns:
            Optimal crossfade duration in seconds
        """
        # Calculate RMS energy for both tracks
        hop_length = 512
        rms1 = librosa.feature.rms(y=audio1, hop_length=hop_length)[0]
        rms2 = librosa.feature.rms(y=audio2, hop_length=hop_length)[0]
        
        # Average energy of last 30 seconds of track 1
        frames_30s = int(30 * self.sample_rate / hop_length)
        energy1 = np.mean(rms1[max(0, len(rms1)-frames_30s):])
        
        # Average energy of first 30 seconds of track 2
        energy2 = np.mean(rms2[:min(frames_30s, len(rms2))])
        
        # Combined energy score (0-1)
        avg_energy = (energy1 + energy2) / 2
        
        # Calculate beats per crossfade based on energy
        # High energy: 4-6 beats, Low energy: 8-12 beats
        if avg_energy > 0.15:  # High energy
            beats_in_crossfade = 4  # Tight, energetic transition
            category = "high-energy"
        elif avg_energy > 0.08:  # Medium energy
            beats_in_crossfade = 6  # Standard transition
            category = "medium-energy"
        else:  # Low energy
            beats_in_crossfade = 10  # Longer, smoother transition
            category = "low-energy"
        
        # Convert beats to seconds using average tempo
        avg_tempo = (tempo1 + tempo2) / 2
        duration = (beats_in_crossfade / avg_tempo) * 60  # BPM to seconds
        
        # Clamp between 2 and 8 seconds
        duration = np.clip(duration, 2.0, 8.0)
        
        logger.info(f"Dynamic crossfade: {duration:.1f}s ({beats_in_crossfade} beats) for {category} tracks (energy={avg_energy:.3f})")
        
        return float(duration)
    
    def find_mix_point(
        self, 
        beats1: np.ndarray, 
        beats2: np.ndarray,
        duration1_frames: int,
        duration2_frames: int,
        audio1: Optional[np.ndarray] = None,
        audio2: Optional[np.ndarray] = None,
        use_structure_analysis: bool = True
    ) -> Tuple[int, int]:
        """
        Find optimal mixing points to play most of both tracks.
        
        Strategy:
        - Play ~85-90% of track 1 before starting crossfade
        - Start track 2 just after any intro/silence (first 5-10%)
        - Align transition on beats for smooth mixing
        
        Args:
            beats1: Beat frames for track 1
            beats2: Beat frames for track 2
            duration1_frames: Total frames in track 1
            duration2_frames: Total frames in track 2
            
        Returns:
            Tuple of (mix_point_track1, mix_point_track2) in frames
        """
        crossfade_frames = int(self.crossfade_duration * self.sample_rate)
        
        # Use structural analysis if available
        if use_structure_analysis and audio1 is not None and audio2 is not None:
            try:
                structure1 = self.detect_intro_outro(audio1, beats1)
                structure2 = self.detect_intro_outro(audio2, beats2)
                
                # Use outro start for track 1, skip intro for track 2
                target_position_1 = structure1['outro_start_sample']
                target_position_2 = structure2['intro_end_sample']
                
                logger.info(f"Using structure-based mix points")
                
            except Exception as e:
                logger.warning(f"Structure analysis failed, falling back to percentage: {e}")
                use_structure_analysis = False
        
        # Fallback to percentage-based approach
        if not use_structure_analysis or audio1 is None or audio2 is None:
            # For track 1: start crossfade near the end (leave room for crossfade)
            target_position_1 = duration1_frames - int(crossfade_frames * 2)
            # For track 2: skip typical intro (5-10%)
            target_position_2 = int(duration2_frames * 0.05)
            logger.info(f"Using percentage-based mix points")
        
        # Find the beat closest to target positions
        if len(beats1) > 0:
            beat_distances = np.abs(beats1 - target_position_1)
            closest_beat_idx = np.argmin(beat_distances)
            mix_point_1 = int(beats1[closest_beat_idx])
        else:
            mix_point_1 = max(0, target_position_1)
        
        # Find beat closest to target position for track 2
        if len(beats2) > 0:
            beat_distances = np.abs(beats2 - target_position_2)
            closest_beat_idx = np.argmin(beat_distances)
            mix_point_2 = int(beats2[closest_beat_idx])
        else:
            mix_point_2 = target_position_2
        
        # Ensure mix point 1 doesn't go past the audio
        mix_point_1 = min(mix_point_1, duration1_frames - crossfade_frames)
        
        logger.info(f"Mix points: Track 1 @ {mix_point_1} frames ({mix_point_1/self.sample_rate:.2f}s), "
                   f"Track 2 @ {mix_point_2} frames ({mix_point_2/self.sample_rate:.2f}s)")
        logger.info(f"Track 1: Playing {mix_point_1/self.sample_rate:.1f}s of {duration1_frames/self.sample_rate:.1f}s "
                   f"({100*mix_point_1/duration1_frames:.1f}%)")
        
        return mix_point_1, mix_point_2
    
    def apply_eq_crossfade(
        self,
        track1_fade: np.ndarray,
        track2_fade: np.ndarray,
        fade_out: np.ndarray,
        fade_in: np.ndarray
    ) -> np.ndarray:
        """
        Apply frequency-selective crossfading (DJ-style EQ automation).
        
        Strategy:
        - Split each track into bass (<250Hz) and highs (>250Hz)
        - Crossfade bass aggressively (clean bassline swap)
        - Crossfade highs more gradually (smooth transition)
        - Recombine for professional sound
        
        Args:
            track1_fade: Fading out segment from track 1
            track2_fade: Fading in segment from track 2
            fade_out: Volume fade curve for track 1
            fade_in: Volume fade curve for track 2
            
        Returns:
            EQ-mixed crossfade section
        """
        from scipy import signal
        
        # Design filters
        nyquist = self.sample_rate / 2
        bass_cutoff = 250 / nyquist  # 250 Hz crossover point
        
        # Butterworth filters (4th order for smooth rolloff)
        sos_lowpass = signal.butter(4, bass_cutoff, 'low', output='sos')
        sos_highpass = signal.butter(4, bass_cutoff, 'high', output='sos')
        
        # === Split track 1 into frequency bands ===
        track1_bass = signal.sosfilt(sos_lowpass, track1_fade)
        track1_highs = signal.sosfilt(sos_highpass, track1_fade)
        
        # === Split track 2 into frequency bands ===
        track2_bass = signal.sosfilt(sos_lowpass, track2_fade)
        track2_highs = signal.sosfilt(sos_highpass, track2_fade)
        
        # === Apply different crossfade curves to different frequency ranges ===
        
        # Bass: Aggressive swap at midpoint (avoids muddy low-end)
        # Create steeper curves for bass
        bass_fade_out = fade_out ** 2  # More aggressive fadeout
        bass_fade_in = fade_in ** 2    # More aggressive fadein
        bass_mixed = track1_bass * bass_fade_out + track2_bass * bass_fade_in
        
        # Highs: Gradual crossfade (smoother for melodies/vocals)
        highs_mixed = track1_highs * fade_out + track2_highs * fade_in
        
        # === Recombine frequency bands ===
        result = bass_mixed + highs_mixed
        
        logger.info("Applied EQ-aware crossfade (bass swap + gradual highs)")
        
        return result
    
    def crossfade_audio(
        self,
        audio1: np.ndarray,
        audio2: np.ndarray,
        mix_point_1: int,
        mix_point_2: int,
        use_eq_automation: bool = True
    ) -> np.ndarray:
        """
        Apply crossfade between two audio tracks.
        
        Args:
            audio1: First audio track
            audio2: Second audio track  
            mix_point_1: Point in track 1 where crossfade starts (frames)
            mix_point_2: Point in track 2 where crossfade starts (frames)
            
        Returns:
            Mixed audio
        """
        crossfade_frames = int(self.crossfade_duration * self.sample_rate)
        
        # Extract segments
        track1_before = audio1[:mix_point_1]
        track1_fade = audio1[mix_point_1:mix_point_1 + crossfade_frames]
        
        track2_fade = audio2[mix_point_2:mix_point_2 + crossfade_frames]
        track2_after = audio2[mix_point_2 + crossfade_frames:]
        
        # Create fade curves (equal power crossfade)
        fade_out = np.linspace(1.0, 0.0, len(track1_fade)) ** 0.5
        fade_in = np.linspace(0.0, 1.0, len(track2_fade)) ** 0.5
        
        # Ensure equal lengths
        min_len = min(len(track1_fade), len(track2_fade))
        if min_len == 0:
            logger.warning("No overlap for fade, concatenating instead")
            return np.concatenate([track1_before, track2_after])
        
        track1_fade = track1_fade[:min_len]
        track2_fade = track2_fade[:min_len]
        fade_out = fade_out[:min_len]
        fade_in = fade_in[:min_len]
        
        # Apply crossfade (with or without EQ automation)
        if use_eq_automation:
            crossfade_section = self.apply_eq_crossfade(
                track1_fade, track2_fade, fade_out, fade_in
            )
        else:
            # Simple equal-power crossfade (no EQ filtering)
            crossfade_section = track1_fade * fade_out + track2_fade * fade_in
            logger.info("Applied simple equal-power crossfade")
        
        # Concatenate all parts
        result = np.concatenate([track1_before, crossfade_section, track2_after])
        
        logger.info(f"Crossfade complete: {len(result)/self.sample_rate:.2f}s total")
        
        return result
    
    def mix_two_tracks(
        self, 
        track1_path: str, 
        track2_path: str, 
        output_path: str,
        tempo_match: bool = True
    ) -> str:
        """
        Mix two audio tracks together with beat matching.
        
        Args:
            track1_path: Path to first audio file
            track2_path: Path to second audio file
            output_path: Path where mixed output will be saved
            tempo_match: Whether to time-stretch to match tempos
            
        Returns:
            Path to the output file
            
        Raises:
            Exception: If mixing fails
        """
        try:
            logger.info(f"Mixing tracks: {track1_path} + {track2_path}")
            
            # Detect beats for both tracks
            beats1, tempo1, audio1 = self.detect_beats(track1_path)
            beats2, tempo2, audio2 = self.detect_beats(track2_path)
            
            # Detect musical keys and check harmonic compatibility
            key1 = self.detect_key(track1_path)
            key2 = self.detect_key(track2_path)
            compatibility = self.check_harmonic_compatibility(key1, key2)
            
            logger.info(f"🎵 Harmonic analysis: {compatibility['reason']}")
            if not compatibility['compatible']:
                logger.warning("⚠️  Warning: Keys may clash - mix may sound dissonant")
            
            # Select transition mode (Apple Music style)
            transition_mode = self.select_transition_mode(
                tempo1, tempo2, compatibility, track1_path, track2_path
            )
            
            # Normalize loudness to prevent volume jumps
            logger.info("Normalizing loudness to -14 LUFS (streaming standard)")
            audio1 = self.normalize_loudness(audio1, target_lufs=-14.0)
            audio2 = self.normalize_loudness(audio2, target_lufs=-14.0)
            
            # Calculate optimal crossfade duration if dynamic mode enabled
            if self.use_dynamic_crossfade:
                original_duration = self.crossfade_duration
                self.crossfade_duration = self.calculate_optimal_crossfade_duration(
                    audio1, audio2, tempo1, tempo2
                )
            
            # Find optimal mix points using structural analysis
            mix_point_1, mix_point_2 = self.find_mix_point(
                beats1, beats2, len(audio1), len(audio2),
                audio1=audio1, audio2=audio2, use_structure_analysis=True
            )
            
            # Apply mixing based on selected mode
            if transition_mode == 'crossfade':
                # Mode B: Simple crossfade (no tempo matching)
                # Used when tempo diff >20 BPM or severe key clash
                logger.info("Using simple crossfade (no time-stretching)")
                mixed_audio = self.crossfade_audio(
                    audio1, audio2, mix_point_1, mix_point_2, use_eq_automation=True
                )
            else:
                # Mode A: Beat-matching with bidirectional tempo ramp
                # Default for compatible tracks
                tempo_match_needed = tempo_match and abs(tempo1 - tempo2) > 1.0
                if tempo_match_needed:
                    logger.info(f"Tempo matching: Only crossfade section will be stretched, track 2 returns to original tempo after")
                
                mixed_audio = self.crossfade_audio_with_tempo(
                    audio1, audio2,
                    mix_point_1, mix_point_2,
                    tempo1, tempo2,
                    use_eq_automation=True,
                    tempo_match=tempo_match_needed
                )
            
            
            # Save output
            sf.write(output_path, mixed_audio, self.sample_rate)
            
            output_size = os.path.getsize(output_path)
            logger.info(f"Mix successful: {output_path} ({output_size} bytes)")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Mixing failed: {str(e)}")
            raise
    
    def mix_playlist(
        self, 
        track_paths: List[str], 
        output_path: str,
        temp_dir: Optional[str] = None
    ) -> str:
        """
        Chain multiple tracks together into a single mix.
        
        Args:
            track_paths: List of paths to audio files (in order)
            output_path: Path where final mix will be saved
            temp_dir: Directory for temporary files (optional)
            
        Returns:
            Path to the output file
        """
        if len(track_paths) < 2:
            raise ValueError("Need at least 2 tracks to mix")
        
        if temp_dir is None:
            temp_dir = tempfile.gettempdir()
        
        logger.info(f"Mixing playlist of {len(track_paths)} tracks")
        
        try:
            # Mix first two tracks
            current_mix = os.path.join(temp_dir, "mix_step_0.wav")
            self.mix_two_tracks(track_paths[0], track_paths[1], current_mix)
            
            # Progressively add remaining tracks
            for i, track_path in enumerate(track_paths[2:], start=1):
                next_mix = os.path.join(temp_dir, f"mix_step_{i}.wav")
                self.mix_two_tracks(current_mix, track_path, next_mix)
                
                # Clean up previous temp file
                if os.path.exists(current_mix):
                    os.remove(current_mix)
                
                current_mix = next_mix
            
            # Move final result to output path
            if current_mix != output_path:
                os.rename(current_mix, output_path)
            
            logger.info(f"Playlist mix complete: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Playlist mixing failed: {str(e)}")
            # Cleanup temp files
            for i in range(len(track_paths) - 1):
                temp_file = os.path.join(temp_dir, f"mix_step_{i}.wav")
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            raise
    
    def get_track_info(self, track_path: str) -> dict:
        """
        Get basic information about an audio file.
        
        Args:
            track_path: Path to audio file
            
        Returns:
            Dictionary with track metadata
        """
        try:
            # Use soundfile for metadata
            info = sf.info(track_path)
            
            return {
                "duration_seconds": info.duration,
                "channels": info.channels,
                "sample_rate": info.samplerate,
                "file_size_bytes": os.path.getsize(track_path)
            }
        except Exception as e:
            logger.error(f"Failed to get track info: {str(e)}")
            raise
    def crossfade_audio_with_tempo(
        self,
        audio1: np.ndarray,
        audio2: np.ndarray,
        mix_point_1: int,
        mix_point_2: int,
        tempo1: float,
        tempo2: float,
        use_eq_automation: bool = True,
        tempo_match: bool = True
    ) -> np.ndarray:
        """
        Apply crossfade with bidirectional tempo matching (Apple Music style).
        
        Uses chunk-based time stretching to avoid phasing artifacts.
        """
        if not tempo_match or abs(tempo1 - tempo2) < 1.0:
            return self.crossfade_audio(audio1, audio2, mix_point_1, mix_point_2, use_eq_automation)
        
        transition_duration = 12.0  # Apple Music uses ~10-15 seconds
        transition_frames = int(transition_duration * self.sample_rate)
        
        # === SECTION 1: Track 1 Before ===
        track1_before = audio1[:mix_point_1]
        
        # === SECTION 2: Dynamic Tempo Ramping (The Fix) ===
        # We slice the transition into small chunks (e.g. 0.5s)
        # For each chunk, we calculate the specific tempo needed and stretch just that piece.
        # This prevents the phasing issues of blending two different-speed tracks.
        
        chunk_duration = 0.5  # 500ms chunks for smooth updates
        chunk_frames = int(chunk_duration * self.sample_rate)
        num_chunks = int(np.ceil(transition_duration / chunk_duration))
        
        t1_parts = []
        t2_parts = []
        
        # Pointers to current position in original files
        idx1 = mix_point_1
        idx2 = mix_point_2
        
        logger.info(f"Generating smooth tempo ramp: {tempo1:.1f} -> {tempo2:.1f} BPM ({num_chunks} chunks)")
        
        for i in range(num_chunks):
            # Calculate progress (0.0 to 1.0)
            progress = i / num_chunks
            
            # Target tempo for this specific moment
            # Both tracks move together from Tempo 1 to Tempo 2
            current_target_tempo = tempo1 + (tempo2 - tempo1) * progress
            
            # Calculate librosa stretch rates
            # rate = target_tempo / source_tempo
            rate1 = current_target_tempo / tempo1
            rate2 = current_target_tempo / tempo2
            
            # Calculate how much INPUT audio we need to generate 'chunk_frames' of OUTPUT
            # librosa time_stretch output_len = input_len / rate
            # therefore: input_len = output_len * rate
            req_input_len1 = int(chunk_frames * rate1)
            req_input_len2 = int(chunk_frames * rate2)
            
            # Extract input slices safely
            slice1 = audio1[idx1 : idx1 + req_input_len1]
            slice2 = audio2[idx2 : idx2 + req_input_len2]
            
            # Pad if we reached end of track
            if len(slice1) < req_input_len1:
                slice1 = np.pad(slice1, (0, req_input_len1 - len(slice1)))
            if len(slice2) < req_input_len2:
                slice2 = np.pad(slice2, (0, req_input_len2 - len(slice2)))
            
            # Apply time stretch to these specific slices
            # We assume constant tempo within this small 0.5s chunk
            s1 = librosa.effects.time_stretch(slice1, rate=rate1)
            s2 = librosa.effects.time_stretch(slice2, rate=rate2)
            
            # Fix length to ensure exact alignment (stretching can vary by a few samples)
            s1 = self._fix_length(s1, chunk_frames)
            s2 = self._fix_length(s2, chunk_frames)
            
            t1_parts.append(s1)
            t2_parts.append(s2)
            
            # Advance pointers
            idx1 += req_input_len1
            idx2 += req_input_len2
            
        # Concatenate the chunks to form the complete ramped transition
        track1_ramped = np.concatenate(t1_parts)
        track2_ramped = np.concatenate(t2_parts)
        
        # === SECTION 3: Volume Crossfade ===
        # Now we have two tracks of identical length that are perfectly tempo-synced
        min_len = min(len(track1_ramped), len(track2_ramped))
        track1_ramped = track1_ramped[:min_len]
        track2_ramped = track2_ramped[:min_len]
        
        volume_fade_out = np.linspace(1.0, 0.0, min_len) ** 0.5
        volume_fade_in = np.linspace(0.0, 1.0, min_len) ** 0.5
        
        if use_eq_automation:
            transition_mixed = self.apply_eq_crossfade(
                track1_ramped, track2_ramped,
                volume_fade_out, volume_fade_in
            )
        else:
            transition_mixed = (track1_ramped * volume_fade_out) + (track2_ramped * volume_fade_in)
            
        # === SECTION 4: Track 2 After ===
        # Continue from where the loop left off
        track2_after = audio2[idx2:]
        
        result = np.concatenate([
            track1_before,
            transition_mixed,
            track2_after
        ])
        
        logger.info(f"Bidirectional ramp complete. Consumed {idx1 - mix_point_1} frames of Track 1 and {idx2 - mix_point_2} frames of Track 2.")
        
        return result
    
    def _fix_length(self, audio: np.ndarray, target_len: int) -> np.ndarray:
        """Helper to pad or trim audio to exact length"""
        if len(audio) < target_len:
            return np.pad(audio, (0, target_len - len(audio)))
        elif len(audio) > target_len:
            return audio[:target_len]
        return audio
