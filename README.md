# WaveGAN Audio Synthesizer

A WaveGAN Audio Synthesizer implemented in PyTorch to generate 1-second raw 1D audio waveforms (16,384 samples at 16kHz).
---
## Dataset for Training 
https://drive.google.com/drive/folders/1OMo7wokyRe9hv1Kr7ldjhTAq1k1efzKz?usp=sharing

## Architecture

This project is built using:
* **Wasserstein GAN with Gradient Penalty (WGAN-GP)** to ensure stable adversarial training.
* **PhaseShuffle** (shift factor = 2) in the discriminator to mitigate periodic alignment artifacts.
* **Transposed 1D Convolutions** in the generator with a large kernel size (25) and stride (4).
* **No Batch Normalization** in the discriminator to protect WGAN-GP gradient stability.

---

## File Structure

* `model.py` - Contains the `PhaseShuffle`, `WaveGANGenerator`, and `WaveGANDiscriminator` networks.
* `dataset.py` - Custom dataset that resamples audio files to 16,000Hz, mixes down to mono, crops/pads to 16,384 samples, and normalizes amplitudes to `[-1.0, 1.0]` recursively. Uses `soundfile` for Windows compatibility.
* `test_agent.py` - Rigorous test suite validating model output shapes, PhaseShuffle modes, and WGAN-GP gradient streams.
* `train.py` - Training pipeline that uses WGAN-GP and exports log-spectrograms + audio to TensorBoard.

---

## Getting Started

### 1. Prerequisites
Ensure you have the required Python dependencies installed:
```bash
pip install torch torchaudio matplotlib tensorboard soundfile soxr
```

### 2. Run the Unit Tests
Validate that the model architecture and gradient calculations are correct:
```bash
python test_agent.py
```

### 3. Generate a Dummy Dataset (Optional)
If you don't have WAV files ready, generate 20 synthetic files (sine sweeps, noise, tones) for testing:
```bash
python -c "import dataset; dataset.create_dummy_dataset('my_dataset', 20)"
```

### 4. Train the Model

To train the WaveGAN model on your WAV directory:
```bash
python train.py --data_dir "path/to/wav/folder" --output_dir "output" --epochs 100 --batch_size 64
```

To run a fast test on the dummy dataset on CPU:
```bash
python train.py --data_dir "my_dataset" --output_dir "output" --epochs 10 --batch_size 4 --num_workers 0 --d_c 8
```

---

## Monitoring Training

Log-spectrograms, training loss curves, and audio playbacks are saved directly to TensorBoard logs. You can visualize them by running:
```bash
tensorboard --logdir output/logs
```
Open `http://localhost:6006` in your web browser. Check the **Audio** tab to listen to samples and the **Images** tab for log-spectrograms.
