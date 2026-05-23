import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import torchaudio
import soundfile

class AudioDataset(Dataset):
    """
    A PyTorch Dataset for loading Waveforms for WaveGAN training or evaluation.
    It reads audio files recursively using soundfile.read to avoid torchaudio's FFmpeg dependencies.
    """
    def __init__(self, directory, training=True, target_length=16384, target_sr=16000):
        """
        Args:
            directory (str): Path to the folder containing wave files.
            training (bool): If True, applies random cropping for waveforms longer than target_length.
                             If False, applies center cropping.
            target_length (int): Target length of waveform in samples (default: 16384).
            target_sr (int): Target sample rate in Hz (default: 16000).
        """
        self.directory = directory
        self.training = training
        self.target_length = target_length
        self.target_sr = target_sr
        
        if not os.path.exists(directory):
            raise ValueError(f"Directory does not exist: {directory}")
            
        # Recursively find all wav files
        self.file_paths = []
        for ext in ('*.wav', '*.WAV'):
            self.file_paths.extend(glob.glob(os.path.join(directory, '**', ext), recursive=True))
            
        self.file_paths = sorted(list(set(self.file_paths)))
        
        if len(self.file_paths) == 0:
            raise ValueError(f"No .wav files found in directory: {directory}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        
        # Load audio using soundfile (safe on Windows)
        try:
            data, sr = soundfile.read(file_path)
        except Exception as e:
            raise RuntimeError(f"Error loading {file_path}: {e}")
            
        waveform = torch.tensor(data, dtype=torch.float32)
        
        # Shape adjustment:
        # If 1D [L] -> [1, L]
        # If 2D [L, C] -> [C, L]
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 2:
            waveform = waveform.t()
        else:
            # Fallback for unexpected dimension count
            waveform = waveform.reshape(-1, waveform.shape[-1])[:1]

        # Mix multi-channel to mono by taking the mean across the channel dimension
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Resample to target_sr if the loaded sample rate doesn't match
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)
            waveform = resampler(waveform)

        length = waveform.shape[1]

        # Pad/clip to exactly target_length samples
        if length < self.target_length:
            waveform = torch.nn.functional.pad(waveform, (0, self.target_length - length))
        elif length > self.target_length:
            if self.training:
                # Random crop
                start = torch.randint(0, length - self.target_length + 1, (1,)).item()
                waveform = waveform[:, start:start + self.target_length]
            else:
                # Center crop
                start = (length - self.target_length) // 2
                waveform = waveform[:, start:start + self.target_length]

        # Normalize amplitude to the strict range [-1.0, 1.0]
        max_val = torch.max(torch.abs(waveform))
        waveform = waveform / (max_val + 1e-8)

        return waveform


def create_dummy_dataset(output_dir, num_samples=20):
    """
    Generates dummy wav files of synthetic sounds to test the pipeline out-of-the-box.
    It writes sine waves, frequency sweeps, noise, and sawtooth waves with varying sample rates and durations.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(num_samples):
        # Alternate sample rates to verify resampling: 16000 Hz and 44100 Hz
        sr = 16000 if i % 2 == 0 else 44100
        # Alternate duration: 1.0s, 1.5s, 2.0s
        duration = 1.0 + (i % 3) * 0.5
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        
        # Alternate synthetic sounds
        sound_type = i % 4
        if sound_type == 0:
            # Sine wave (e.g. 220Hz + harmonic offsets)
            freq = 220.0 + (i * 20.0)
            data = np.sin(2 * np.pi * freq * t)
        elif sound_type == 1:
            # Frequency sweep (chirp)
            freq_start = 100.0
            freq_end = 1000.0 + (i * 50.0)
            # linear frequency sweep phase
            phase = 2 * np.pi * (freq_start * t + 0.5 * (freq_end - freq_start) * (t ** 2) / duration)
            data = np.sin(phase)
        elif sound_type == 2:
            # White noise
            data = np.random.uniform(-1.0, 1.0, len(t))
        else:
            # Sawtooth wave
            freq = 110.0 + (i * 10.0)
            data = 2.0 * (t * freq - np.floor(0.5 + t * freq))
            
        # Scaling amplitude to not clip, and to check if normalization scales it back to 1.0
        data = data * 0.75
        
        file_path = os.path.join(output_dir, f"dummy_{i:03d}.wav")
        # Save to disk
        soundfile.write(file_path, data, sr)
