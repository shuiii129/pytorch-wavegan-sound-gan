import unittest
import os
import shutil
import torch
import torch.nn as nn

from model import PhaseShuffle, WaveGANGenerator, WaveGANDiscriminator
from dataset import AudioDataset, create_dummy_dataset

class TestWaveGAN(unittest.TestCase):
    def test_generator_shape_and_range(self):
        """Verify WaveGANGenerator maps latent vectors z ~ N(0, I) to [B, 1, 16384] and output is within [-1.0, 1.0]."""
        B = 4
        latent_dim = 100
        generator = WaveGANGenerator(d_c=32, latent_dim=latent_dim)
        z = torch.randn(B, latent_dim)
        output = generator(z)
        
        # Verify shape
        self.assertEqual(output.shape, (B, 1, 16384))
        
        # Verify range [-1.0, 1.0] due to Tanh activation
        self.assertTrue(torch.all(output >= -1.0), "Generator output has values less than -1.0")
        self.assertTrue(torch.all(output <= 1.0), "Generator output has values greater than 1.0")

    def test_discriminator_shape(self):
        """Verify WaveGANDiscriminator maps raw waveforms of shape [B, 1, 16384] to [B, 1]."""
        B = 4
        discriminator = WaveGANDiscriminator(d_c=32)
        x = torch.randn(B, 1, 16384)
        output = discriminator(x)
        
        # Verify shape
        self.assertEqual(output.shape, (B, 1))

    def test_no_batch_norm_in_discriminator(self):
        """Verify that there are no Batch Normalization layers in the Discriminator."""
        discriminator = WaveGANDiscriminator(d_c=32)
        
        # Loop through all submodules and check if any is a batch norm layer
        for name, module in discriminator.named_modules():
            classname = module.__class__.__name__
            self.assertFalse(
                "BatchNorm" in classname,
                f"Batch Normalization layer '{name}' ({classname}) found in WaveGANDiscriminator!"
            )

    def test_phase_shuffle_behavior(self):
        """Verify PhaseShuffle train vs. eval execution mode behavior."""
        module = PhaseShuffle(shift_factor=2)
        
        # Create a distinct non-constant input tensor to verify roll behavior
        B, C, L = 4, 1, 20
        x = torch.arange(L, dtype=torch.float32).view(1, 1, L).repeat(B, C, 1)
        
        # 1. Eval mode: output should be exactly equal to input
        module.eval()
        output_eval = module(x)
        self.assertTrue(torch.equal(output_eval, x), "In eval mode, output is not equal to input")
        
        # 2. Train mode: shape preserved and output is rolled/shifted by some offset
        module.train()
        output_train = module(x)
        
        # Check shape preservation
        self.assertEqual(output_train.shape, x.shape)
        
        # Since shifts are random, we run multiple trials to verify that output is shifted.
        # Shift factor = 2 means possible shifts are {-2, -1, 0, 1, 2}.
        # For a batch of size 4, the probability that all shifts are 0 is (1/5)^4 = 0.0016.
        # We run 20 trials; the probability of all trials having all 0 shifts is extremely negligible.
        some_shifts_detected = False
        for _ in range(20):
            out = module(x)
            if not torch.equal(out, x):
                some_shifts_detected = True
                # Elements must be preserved (i.e. circular wrapping), so sum should be the same
                self.assertAlmostEqual(out.sum().item(), x.sum().item(), places=4)
                break
                
        self.assertTrue(some_shifts_detected, "In train mode, no random shifts were detected across multiple runs")

    def test_gradient_and_nan_validation(self):
        """Verify WGAN-GP loss forward pass and gradient streams have no NaNs and both weights receive gradients."""
        B = 4
        latent_dim = 100
        lambda_val = 10.0
        
        generator = WaveGANGenerator(d_c=16, latent_dim=latent_dim)
        discriminator = WaveGANDiscriminator(d_c=16)
        
        # Generate inputs
        x = torch.randn(B, 1, 16384)
        z = torch.randn(B, latent_dim)
        
        # Forward pass Generator
        x_tilde = generator(z)
        self.assertFalse(torch.isnan(x_tilde).any(), "NaNs found in generator forward pass output")
        
        # Forward pass Discriminator
        y_real = discriminator(x)
        y_fake = discriminator(x_tilde)
        self.assertFalse(torch.isnan(y_real).any(), "NaNs found in discriminator forward pass on real samples")
        self.assertFalse(torch.isnan(y_fake).any(), "NaNs found in discriminator forward pass on fake samples")
        
        # Sample random epsilon ~ U(0, 1) for interpolates
        epsilon = torch.rand(B, 1, 1)
        x_hat = epsilon * x + (1.0 - epsilon) * x_tilde
        x_hat.requires_grad_(True)
        
        # Forward interpolates
        y_hat = discriminator(x_hat)
        self.assertFalse(torch.isnan(y_hat).any(), "NaNs found in discriminator forward pass on interpolates")
        
        # Compute gradients of output w.r.t x_hat
        grad_outputs = torch.ones_like(y_hat)
        gradients = torch.autograd.grad(
            outputs=y_hat,
            inputs=x_hat,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Verify gradient values are valid
        self.assertFalse(torch.isnan(gradients).any(), "NaNs found in gradients of output w.r.t interpolates")
        self.assertFalse(torch.isinf(gradients).any(), "Infs found in gradients of output w.r.t interpolates")
        
        # Compute WGAN-GP gradient penalty
        # gradients shape is [B, 1, 16384] -> norm over dim=2 computes L2 norm across 16384 samples
        gp = ((gradients.norm(2, dim=2) - 1.0) ** 2).mean() * lambda_val
        self.assertFalse(torch.isnan(gp).any(), "NaNs found in gradient penalty calculation")
        
        # Total loss (joint computational graph to check gradients for G and D)
        loss = y_fake.mean() - y_real.mean() + gp
        
        generator.zero_grad()
        discriminator.zero_grad()
        
        # Backward pass
        loss.backward()
        
        # Verify gradients of Generator weights are valid and non-zero
        for name, param in generator.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Generator parameter '{name}' did not receive a gradient")
                self.assertFalse(torch.isnan(param.grad).any(), f"Generator parameter '{name}' gradient has NaNs")
                self.assertFalse(torch.isinf(param.grad).any(), f"Generator parameter '{name}' gradient has Infs")
                self.assertTrue(param.grad.norm() > 0, f"Generator parameter '{name}' gradient is zero")
                
        # Verify gradients of Discriminator weights are valid and non-zero
        for name, param in discriminator.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Discriminator parameter '{name}' did not receive a gradient")
                self.assertFalse(torch.isnan(param.grad).any(), f"Discriminator parameter '{name}' gradient has NaNs")
                self.assertFalse(torch.isinf(param.grad).any(), f"Discriminator parameter '{name}' gradient has Infs")
                # fc.bias mathematically cancels out in the WGAN loss (y_fake.mean() - y_real.mean()) 
                # and does not participate in the gradient penalty computation, so its gradient is 0.
                if name != "fc.bias":
                    self.assertTrue(param.grad.norm() > 0, f"Discriminator parameter '{name}' gradient is zero")

    def test_dataset_validation(self):
        """Verify that loaded waveforms from AudioDataset have correct shapes, ranges, and normalization."""
        # Create a temp directory for dummy wav dataset inside current folder
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_test_dataset")
        
        try:
            # Create dummy dataset of 5 samples
            create_dummy_dataset(temp_dir, num_samples=5)
            
            # Instantiate AudioDataset
            dataset = AudioDataset(temp_dir, training=True)
            self.assertEqual(len(dataset), 5)
            
            # Load and verify waveform properties
            for i in range(len(dataset)):
                waveform = dataset[i]
                
                # Check shape: [1, 16384]
                self.assertEqual(waveform.shape, (1, 16384))
                
                # Check range strictly within [-1.0, 1.0]
                self.assertTrue(torch.all(waveform >= -1.0), f"Waveform {i} has elements less than -1.0")
                self.assertTrue(torch.all(waveform <= 1.0), f"Waveform {i} has elements greater than 1.0")
                
                # Verify no NaNs or Infs
                self.assertFalse(torch.isnan(waveform).any(), f"Waveform {i} contains NaNs")
                self.assertFalse(torch.isinf(waveform).any(), f"Waveform {i} contains Infs")
        finally:
            # Clean up the temp directory
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

if __name__ == "__main__":
    unittest.main()
