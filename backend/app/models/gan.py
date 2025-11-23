"""
Tabular GAN for data augmentation (minority class oversampling).
Implements WGAN-GP for training stability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Generator(nn.Module):
    """
    Generator network for tabular data synthesis.
    """
    
    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: list = [128, 256]
    ):
        """
        Args:
            latent_dim: Dimension of latent noise vector
            output_dim: Dimension of generated samples (number of features)
            hidden_dims: List of hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        prev_dim = latent_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
        
        # Output layer with tanh for normalized data
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Tanh())
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Generate synthetic samples from noise.
        
        Args:
            z: Latent noise [batch_size, latent_dim]
            
        Returns:
            Generated samples [batch_size, output_dim]
        """
        return self.model(z)


class Discriminator(nn.Module):
    """
    Discriminator network (critic) for WGAN-GP.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = [256, 128]
    ):
        """
        Args:
            input_dim: Dimension of input samples
            hidden_dims: List of hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Output layer (Wasserstein distance, no sigmoid)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute realness score.
        
        Args:
            x: Input samples [batch_size, input_dim]
            
        Returns:
            Scores [batch_size, 1]
        """
        return self.model(x)


class TabularGAN:
    """
    Tabular GAN with WGAN-GP for minority class augmentation.
    """
    
    def __init__(
        self,
        data_dim: int,
        latent_dim: int = 32,
        generator_dims: list = [128, 256],
        discriminator_dims: list = [256, 128],
        lr: float = 0.0002,
        beta1: float = 0.5,
        gradient_penalty_lambda: float = 10.0,
        device: str = 'cpu'
    ):
        """
        Args:
            data_dim: Dimension of data samples
            latent_dim: Dimension of latent noise
            generator_dims: Generator hidden dimensions
            discriminator_dims: Discriminator hidden dimensions
            lr: Learning rate
            beta1: Adam beta1 parameter
            gradient_penalty_lambda: Gradient penalty coefficient
            device: Training device
        """
        self.data_dim = data_dim
        self.latent_dim = latent_dim
        self.gradient_penalty_lambda = gradient_penalty_lambda
        self.device = device
        
        # Create networks
        self.generator = Generator(latent_dim, data_dim, generator_dims).to(device)
        self.discriminator = Discriminator(data_dim, discriminator_dims).to(device)
        
        # Optimizers
        self.g_optimizer = torch.optim.Adam(
            self.generator.parameters(),
            lr=lr,
            betas=(beta1, 0.999)
        )
        self.d_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=lr,
            betas=(beta1, 0.999)
        )
    
    def compute_gradient_penalty(
        self,
        real_samples: torch.Tensor,
        fake_samples: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gradient penalty for WGAN-GP.
        
        Args:
            real_samples: Real data samples
            fake_samples: Generated samples
            
        Returns:
            Gradient penalty value
        """
        batch_size = real_samples.size(0)
        
        # Random interpolation
        alpha = torch.rand(batch_size, 1).to(self.device)
        interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
        
        # Discriminator output for interpolated samples
        d_interpolates = self.discriminator(interpolates)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Compute penalty
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        penalty = torch.mean((gradient_norm - 1) ** 2)
        
        return penalty
    
    def train_step(
        self,
        real_samples: torch.Tensor,
        n_critic: int = 5
    ) -> Tuple[float, float]:
        """
        Perform one training step.
        
        Args:
            real_samples: Batch of real samples
            n_critic: Number of discriminator updates per generator update
            
        Returns:
            d_loss: Discriminator loss
            g_loss: Generator loss
        """
        batch_size = real_samples.size(0)
        real_samples = real_samples.to(self.device)
        
        # Train Discriminator
        d_loss_total = 0.0
        for _ in range(n_critic):
            self.d_optimizer.zero_grad()
            
            # Real samples
            real_validity = self.discriminator(real_samples)
            
            # Fake samples
            z = torch.randn(batch_size, self.latent_dim).to(self.device)
            fake_samples = self.generator(z).detach()
            fake_validity = self.discriminator(fake_samples)
            
            # Gradient penalty
            gp = self.compute_gradient_penalty(real_samples, fake_samples)
            
            # Wasserstein loss with gradient penalty
            d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + self.gradient_penalty_lambda * gp
            
            d_loss.backward()
            self.d_optimizer.step()
            d_loss_total += d_loss.item()
        
        d_loss_avg = d_loss_total / n_critic
        
        # Train Generator
        self.g_optimizer.zero_grad()
        
        z = torch.randn(batch_size, self.latent_dim).to(self.device)
        fake_samples = self.generator(z)
        fake_validity = self.discriminator(fake_samples)
        
        # Generator loss (maximize discriminator output for fake samples)
        g_loss = -torch.mean(fake_validity)
        
        g_loss.backward()
        self.g_optimizer.step()
        
        return d_loss_avg, g_loss.item()
    
    def generate(self, n_samples: int) -> torch.Tensor:
        """
        Generate synthetic samples.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Generated samples [n_samples, data_dim]
        """
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim).to(self.device)
            fake_samples = self.generator(z)
        self.generator.train()
        return fake_samples


def train_gan(
    gan: TabularGAN,
    train_data: torch.Tensor,
    epochs: int = 200,
    batch_size: int = 64,
    n_critic: int = 5,
    verbose: bool = True
) -> TabularGAN:
    """
    Train GAN on minority class data.
    
    Args:
        gan: TabularGAN instance
        train_data: Training data (minority class samples)
        epochs: Number of training epochs
        batch_size: Batch size
        n_critic: Discriminator updates per generator update
        verbose: Print progress
        
    Returns:
        Trained GAN
    """
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create dataloader
    dataset = TensorDataset(train_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    gan.generator.train()
    gan.discriminator.train()
    
    for epoch in range(epochs):
        d_losses = []
        g_losses = []
        
        for (batch,) in dataloader:
            d_loss, g_loss = gan.train_step(batch, n_critic=n_critic)
            d_losses.append(d_loss)
            g_losses.append(g_loss)
        
        if verbose and (epoch + 1) % 20 == 0:
            avg_d_loss = sum(d_losses) / len(d_losses)
            avg_g_loss = sum(g_losses) / len(g_losses)
            print(f"GAN Epoch {epoch + 1}/{epochs}, D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}")
    
    if verbose:
        print("GAN training complete!")
    
    return gan
