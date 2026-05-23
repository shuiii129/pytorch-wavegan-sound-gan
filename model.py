import torch
import torch.nn as nn

class PhaseShuffle(nn.Module):
    """
    PhaseShuffle randomly shifts 1D tensors along the last dimension (time)
    by a random integer n drawn uniformly from [-shift_factor, shift_factor].
    Circular wrapping is used for boundaries.
    """
    def __init__(self, shift_factor=2):
        super(PhaseShuffle, self).__init__()
        self.shift_factor = shift_factor

    def forward(self, x):
        if not self.training or self.shift_factor <= 0:
            return x
        
        batch_size = x.size(0)
        # Generate random integer shift n in [-shift_factor, shift_factor] for each batch item
        shifts = torch.randint(-self.shift_factor, self.shift_factor + 1, (batch_size,), device=x.device)
        
        # Roll each sample in the batch along the time dimension (dim -1)
        shifted_samples = []
        for i in range(batch_size):
            shifted_samples.append(torch.roll(x[i], shifts[i].item(), dims=-1))
            
        return torch.stack(shifted_samples, dim=0)


class WaveGANGenerator(nn.Module):
    """
    WaveGAN Generator mapping latent vectors to raw audio waveforms.
    Maps latent vector z ~ N(0, I) (dimension 100) to [Batch, 1, 16384].
    """
    def __init__(self, d_c=64, latent_dim=100):
        super(WaveGANGenerator, self).__init__()
        self.d_c = d_c
        self.latent_dim = latent_dim
        
        # Fully connected layer to project z to [B, 16 * d_c, 16]
        self.fc = nn.Linear(self.latent_dim, 16 * 16 * self.d_c)
        self.relu = nn.ReLU()
        
        # 5 layers of ConvTranspose1d with kernel=25, stride=4, padding=11, output_padding=1
        self.conv1 = nn.ConvTranspose1d(16 * self.d_c, 8 * self.d_c, kernel_size=25, stride=4, padding=11, output_padding=1)
        self.conv2 = nn.ConvTranspose1d(8 * self.d_c, 4 * self.d_c, kernel_size=25, stride=4, padding=11, output_padding=1)
        self.conv3 = nn.ConvTranspose1d(4 * self.d_c, 2 * self.d_c, kernel_size=25, stride=4, padding=11, output_padding=1)
        self.conv4 = nn.ConvTranspose1d(2 * self.d_c, self.d_c, kernel_size=25, stride=4, padding=11, output_padding=1)
        self.conv5 = nn.ConvTranspose1d(self.d_c, 1, kernel_size=25, stride=4, padding=11, output_padding=1)
        
        self.tanh = nn.Tanh()

    def forward(self, z):
        # z: [B, latent_dim]
        x = self.fc(z)
        x = x.view(-1, 16 * self.d_c, 16)
        x = self.relu(x)
        
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.tanh(self.conv5(x))
        
        return x


class WaveGANDiscriminator(nn.Module):
    """
    WaveGAN Discriminator mapping [Batch, 1, 16384] to scalar score [Batch, 1].
    Uses PhaseShuffle and has absolutely no Batch Normalization.
    """
    def __init__(self, d_c=64, shift_factor=2):
        super(WaveGANDiscriminator, self).__init__()
        self.d_c = d_c
        
        # 5 layers of Conv1d with kernel=25, stride=4, padding=11
        self.conv1 = nn.Conv1d(1, self.d_c, kernel_size=25, stride=4, padding=11)
        self.conv2 = nn.Conv1d(self.d_c, 2 * self.d_c, kernel_size=25, stride=4, padding=11)
        self.conv3 = nn.Conv1d(2 * self.d_c, 4 * self.d_c, kernel_size=25, stride=4, padding=11)
        self.conv4 = nn.Conv1d(4 * self.d_c, 8 * self.d_c, kernel_size=25, stride=4, padding=11)
        self.conv5 = nn.Conv1d(8 * self.d_c, 16 * self.d_c, kernel_size=25, stride=4, padding=11)
        
        self.lrelu = nn.LeakyReLU(0.2)
        
        self.shuf1 = PhaseShuffle(shift_factor=shift_factor)
        self.shuf2 = PhaseShuffle(shift_factor=shift_factor)
        self.shuf3 = PhaseShuffle(shift_factor=shift_factor)
        self.shuf4 = PhaseShuffle(shift_factor=shift_factor)
        self.shuf5 = PhaseShuffle(shift_factor=shift_factor)
        
        # Linear layer of size 256 * d_c -> 1
        self.fc = nn.Linear(256 * self.d_c, 1)

    def forward(self, x):
        # x: [B, 1, 16384]
        x = self.shuf1(self.lrelu(self.conv1(x)))
        x = self.shuf2(self.lrelu(self.conv2(x)))
        x = self.shuf3(self.lrelu(self.conv3(x)))
        x = self.shuf4(self.lrelu(self.conv4(x)))
        x = self.shuf5(self.lrelu(self.conv5(x)))
        
        # Flatten from [B, 16 * d_c, 16] to [B, 256 * d_c]
        x = x.view(-1, 256 * self.d_c)
        
        score = self.fc(x)
        return score
