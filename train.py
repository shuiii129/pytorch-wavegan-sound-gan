import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Use Agg backend for matplotlib to avoid UI display errors in non-interactive environments
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import soundfile as sf

from model import WaveGANGenerator, WaveGANDiscriminator
from dataset import AudioDataset, create_dummy_dataset

def compute_gradient_penalty(discriminator, real_samples, fake_samples, device):
    """Calculates the gradient penalty for WGAN-GP."""
    # Random weight term for interpolation between real and fake samples
    alpha = torch.rand(real_samples.size(0), 1, 1, device=device)
    # Get random interpolation between real and fake samples
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = discriminator(interpolates)
    
    fake = torch.ones(real_samples.size(0), 1, device=device, requires_grad=False)
    
    # Get gradient w.r.t. interpolates
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()
    return gradient_penalty

def save_spectrogram_to_tensorboard(writer, tag, waveform, step, sample_rate=16000):
    """Computes log-spectrogram using matplotlib and writes it to TensorBoard."""
    # Ensure waveform is a 1D numpy array on CPU
    if torch.is_tensor(waveform):
        waveform = waveform.detach().cpu().squeeze().numpy()
    else:
        waveform = np.squeeze(waveform)
        
    fig, ax = plt.subplots(figsize=(6, 4))
    try:
        # Compute and plot spectrogram
        # NFFT=256, noverlap=128 matches common settings for 16kHz audio (8ms window, 4ms hop)
        ax.specgram(waveform, Fs=sample_rate, NFFT=256, noverlap=128, cmap='viridis')
        ax.set_title('Log-Spectrogram')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        
        # Write figure to TensorBoard
        writer.add_figure(tag, fig, global_step=step)
    except Exception as e:
        print(f"Error rendering spectrogram for {tag}: {e}")
    finally:
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="WaveGAN Audio Synthesizer Training Loop")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing WAV training files")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save checkpoints and samples")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--d_c", type=int, default=64, help="Model channel multiplier")
    parser.add_argument("--n_critic", type=int, default=5, help="Number of Discriminator updates per Generator update")
    parser.add_argument("--lambda_gp", type=float, default=10.0, help="Gradient penalty lambda")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (Adam)")
    parser.add_argument("--beta1", type=float, default=0.5, help="Adam beta1")
    parser.add_argument("--beta2", type=float, default=0.9, help="Adam beta2")
    parser.add_argument("--save_interval", type=int, default=5, help="Save interval (epochs)")
    parser.add_argument("--log_interval", type=int, default=50, help="Logging interval (iterations)")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of data loader workers")
    parser.add_argument("--latent_dim", type=int, default=100, help="Generator latent dimension")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    samples_dir = os.path.join(args.output_dir, "samples")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training using device: {device}")

    # Log parameters
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "logs"))

    # Load dataset
    print(f"Loading data from {args.data_dir}...")
    dataset = AudioDataset(args.data_dir, training=True)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )
    print(f"Dataset size: {len(dataset)} samples. Batches: {len(dataloader)}")

    # Instantiate models
    generator = WaveGANGenerator(d_c=args.d_c, latent_dim=args.latent_dim).to(device)
    discriminator = WaveGANDiscriminator(d_c=args.d_c).to(device)

    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    # Fixed latent vectors for validation and progress monitoring
    fixed_noise = torch.randn(5, args.latent_dim, device=device)

    global_step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        
        for i, real_audio in enumerate(dataloader):
            # Shape of real_audio is [B, 1, 16384]
            real_audio = real_audio.to(device)
            batch_size = real_audio.size(0)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()

            # Sample noise as generator input
            z = torch.randn(batch_size, args.latent_dim, device=device)
            # Generate a batch of fake audio
            fake_audio = generator(z)

            # Real & fake scores
            real_scores = discriminator(real_audio)
            fake_scores = discriminator(fake_audio.detach())

            # Gradient penalty
            gp = compute_gradient_penalty(discriminator, real_audio, fake_audio.detach(), device)

            # Adversarial loss (Wasserstein loss with GP)
            d_loss = fake_scores.mean() - real_scores.mean() + args.lambda_gp * gp

            d_loss.backward()
            optimizer_D.step()

            # -----------------
            #  Train Generator
            # -----------------
            # Train generator every n_critic iterations
            if global_step % args.n_critic == 0:
                optimizer_G.zero_grad()

                # Generate fake audio
                z = torch.randn(batch_size, args.latent_dim, device=device)
                fake_audio_g = generator(z)

                # Adversarial loss
                fake_scores_g = discriminator(fake_audio_g)
                g_loss = -fake_scores_g.mean()

                g_loss.backward()
                optimizer_G.step()

                # Log Generator stats
                writer.add_scalar("Loss/Generator", g_loss.item(), global_step)

            # Log Discriminator stats
            writer.add_scalar("Loss/Discriminator", d_loss.item(), global_step)
            writer.add_scalar("Loss/Gradient_Penalty", gp.item(), global_step)
            writer.add_scalar("Stats/Real_Scores", real_scores.mean().item(), global_step)
            writer.add_scalar("Stats/Fake_Scores", fake_scores.mean().item(), global_step)

            if global_step % args.log_interval == 0:
                elapsed = time.time() - start_time
                print(
                    f"[Epoch {epoch}/{args.epochs}] [Batch {i}/{len(dataloader)}] "
                    f"[D Loss: {d_loss.item():.4f}] [GP: {gp.item():.4f}] "
                    f"Time elapsed: {elapsed:.2f}s"
                )

            global_step += 1

        # ---------------------
        #  Epoch End Logging
        # ---------------------
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            generator.eval()
            with torch.no_grad():
                # Generate audio from fixed latent vectors
                gen_samples = generator(fixed_noise).cpu().squeeze(1).numpy() # shape [5, 16384]
                
                for idx, sample in enumerate(gen_samples):
                    # Save audio to disk
                    audio_path = os.path.join(samples_dir, f"epoch_{epoch}_sample_{idx}.wav")
                    sf.write(audio_path, sample, 16000)
                    
                    # Log audio to TensorBoard
                    # sf.write produces audio with amplitude in range [-1.0, 1.0], convert to tensor for TB
                    sample_tensor = torch.tensor(sample).unsqueeze(0) # [1, 16384]
                    writer.add_audio(f"Audio/Sample_{idx}", sample_tensor, global_step=global_step, sample_rate=16000)
                    
                    # Render and log spectrogram
                    save_spectrogram_to_tensorboard(writer, f"Spectrogram/Sample_{idx}", sample, global_step, sample_rate=16000)

            # Save model checkpoint
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'optimizer_G_state_dict': optimizer_G.state_dict(),
                'optimizer_D_state_dict': optimizer_D.state_dict(),
                'global_step': global_step
            }, checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")

    writer.close()
    print("Training finished.")

if __name__ == "__main__":
    main()
