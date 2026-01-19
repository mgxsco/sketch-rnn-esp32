#!/usr/bin/env python3
"""
Minimal Sketch-RNN Decoder Training Script

Trains a tiny unconditional decoder for ESP32 deployment.
Architecture: LSTM(128) + MDN(20 mixtures)
Target size: ~85K params (~170KB float16)

Usage:
    python train_tiny_sketch_rnn.py --category cat --epochs 50
    python train_tiny_sketch_rnn.py --category flower --hidden 64 --mixtures 10
"""

import argparse
import json
import os
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.distributions import Categorical
import urllib.request
import math

# QuickDraw dataset URL template
QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{}.npz"

class QuickDrawDataset(Dataset):
    """QuickDraw stroke dataset in stroke-3 format"""

    def __init__(self, category, max_seq_len=200, data_dir="data"):
        self.max_seq_len = max_seq_len
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        # Download if needed
        filepath = os.path.join(data_dir, f"{category}.npz")
        if not os.path.exists(filepath):
            print(f"Downloading {category} dataset...")
            url = QUICKDRAW_URL.format(category)
            urllib.request.urlretrieve(url, filepath)

        # Load data
        data = np.load(filepath, allow_pickle=True, encoding='latin1')
        self.train = data['train']
        self.valid = data['valid']
        self.test = data['test']

        # Use training data
        self.strokes = self.train

        # Compute normalization stats
        all_deltas = np.vstack([s[:, :2] for s in self.strokes])
        self.scale = np.std(all_deltas)

        print(f"Loaded {len(self.strokes)} training samples, scale={self.scale:.2f}")

    def __len__(self):
        return len(self.strokes)

    def __getitem__(self, idx):
        stroke = self.strokes[idx].astype(np.float32)

        # Normalize deltas
        stroke[:, :2] /= self.scale

        # Truncate or pad
        if len(stroke) > self.max_seq_len:
            stroke = stroke[:self.max_seq_len]

        # Convert stroke-3 [dx, dy, pen_state] to stroke-5 [dx, dy, p1, p2, p3]
        seq_len = len(stroke)
        stroke5 = np.zeros((seq_len, 5), dtype=np.float32)
        stroke5[:, :2] = stroke[:, :2]  # dx, dy

        # pen_state: 0=pen_down, 1=pen_up, 2=end
        for i, p in enumerate(stroke[:, 2].astype(int)):
            if p == 0:
                stroke5[i, 2] = 1  # pen_down
            elif p == 1:
                stroke5[i, 3] = 1  # pen_up
            else:
                stroke5[i, 4] = 1  # pen_end

        return torch.from_numpy(stroke5)

    def collate_fn(self, batch):
        """Pad sequences to same length"""
        lengths = [len(s) for s in batch]
        max_len = max(lengths)

        padded = torch.zeros(len(batch), max_len, 5)
        for i, s in enumerate(batch):
            padded[i, :len(s)] = s
            # Mark padding as pen_end
            padded[i, len(s):, 4] = 1

        return padded, torch.tensor(lengths)


class SketchRNNDecoder(nn.Module):
    """
    Minimal Sketch-RNN decoder for unconditional generation.

    Args:
        hidden_size: LSTM hidden dimension (default: 128)
        num_mixtures: Number of GMM components (default: 20)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(self, hidden_size=128, num_mixtures=20, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_mixtures = num_mixtures

        # Input: [dx, dy, pen_down, pen_up, pen_end]
        self.input_size = 5

        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0
        )

        self.dropout = nn.Dropout(dropout)

        # MDN output layer
        # For each mixture: pi, mu_x, mu_y, sigma_x, sigma_y, rho
        # Plus 3 pen states
        self.mdn_output = nn.Linear(hidden_size, num_mixtures * 6 + 3)

        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Model parameters: {total_params:,}")
        print(f"  LSTM: {sum(p.numel() for p in self.lstm.parameters()):,}")
        print(f"  MDN: {sum(p.numel() for p in self.mdn_output.parameters()):,}")

    def forward(self, x, hidden=None):
        """
        Forward pass.

        Args:
            x: Input sequence [batch, seq_len, 5]
            hidden: Optional initial hidden state

        Returns:
            params: MDN parameters
            hidden: Final hidden state
        """
        batch_size, seq_len, _ = x.shape

        # LSTM forward
        lstm_out, hidden = self.lstm(x, hidden)
        lstm_out = self.dropout(lstm_out)

        # MDN output
        output = self.mdn_output(lstm_out)

        # Parse MDN parameters
        M = self.num_mixtures

        # Split output
        pi = output[:, :, :M]  # mixture weights
        mu_x = output[:, :, M:2*M]
        mu_y = output[:, :, 2*M:3*M]
        sigma_x = output[:, :, 3*M:4*M]
        sigma_y = output[:, :, 4*M:5*M]
        rho = output[:, :, 5*M:6*M]
        pen_logits = output[:, :, 6*M:]

        # Apply activations
        pi = F.softmax(pi, dim=-1)
        sigma_x = torch.exp(sigma_x)
        sigma_y = torch.exp(sigma_y)
        rho = torch.tanh(rho)

        return {
            'pi': pi,
            'mu_x': mu_x,
            'mu_y': mu_y,
            'sigma_x': sigma_x,
            'sigma_y': sigma_y,
            'rho': rho,
            'pen_logits': pen_logits
        }, hidden

    def sample(self, hidden=None, max_len=200, temperature=0.4, device='cpu'):
        """Generate a drawing sample."""
        self.eval()

        with torch.no_grad():
            # Start token: pen_down
            x = torch.zeros(1, 1, 5, device=device)
            x[0, 0, 2] = 1  # pen_down

            strokes = []

            for _ in range(max_len):
                params, hidden = self.forward(x, hidden)

                # Sample from MDN
                dx, dy, pen = self._sample_mdn(params, temperature)

                strokes.append([dx, dy, pen])

                if pen == 2:  # pen_end
                    break

                # Prepare next input
                x = torch.zeros(1, 1, 5, device=device)
                x[0, 0, 0] = dx
                x[0, 0, 1] = dy
                x[0, 0, 2 + pen] = 1

        return np.array(strokes)

    def _sample_mdn(self, params, temperature):
        """Sample from MDN output."""
        # Get last timestep
        pi = params['pi'][0, -1].cpu().numpy()
        mu_x = params['mu_x'][0, -1].cpu().numpy()
        mu_y = params['mu_y'][0, -1].cpu().numpy()
        sigma_x = params['sigma_x'][0, -1].cpu().numpy()
        sigma_y = params['sigma_y'][0, -1].cpu().numpy()
        rho = params['rho'][0, -1].cpu().numpy()
        pen_logits = params['pen_logits'][0, -1].cpu().numpy()

        # Temperature scaling
        pi = np.log(pi + 1e-8) / temperature
        pi = np.exp(pi) / np.sum(np.exp(pi))

        # Sample mixture
        k = np.random.choice(len(pi), p=pi)

        # Sample from bivariate normal
        mu = np.array([mu_x[k], mu_y[k]])
        sx, sy = sigma_x[k] * np.sqrt(temperature), sigma_y[k] * np.sqrt(temperature)
        r = rho[k]

        # Bivariate normal sampling
        z1, z2 = np.random.randn(2)
        dx = mu[0] + sx * z1
        dy = mu[1] + sy * (r * z1 + np.sqrt(1 - r*r) * z2)

        # Sample pen state
        pen_logits = pen_logits / temperature
        pen_probs = np.exp(pen_logits) / np.sum(np.exp(pen_logits))
        pen = np.random.choice(3, p=pen_probs)

        return dx, dy, pen


def bivariate_normal_pdf(dx, dy, mu_x, mu_y, sigma_x, sigma_y, rho):
    """Compute bivariate normal PDF."""
    z_x = (dx - mu_x) / sigma_x
    z_y = (dy - mu_y) / sigma_y
    z = z_x**2 + z_y**2 - 2 * rho * z_x * z_y

    norm = 2 * math.pi * sigma_x * sigma_y * torch.sqrt(1 - rho**2)
    exp_term = torch.exp(-z / (2 * (1 - rho**2)))

    return exp_term / norm


def sketch_loss(params, target, lengths):
    """
    Compute Sketch-RNN loss.

    Args:
        params: MDN parameters from forward pass
        target: Target strokes [batch, seq_len, 5]
        lengths: Sequence lengths
    """
    batch_size, max_len, _ = target.shape

    # Shift for teacher forcing: predict next from current
    # Input is t, target is t+1
    dx = target[:, 1:, 0:1]  # [batch, seq_len-1, 1]
    dy = target[:, 1:, 1:2]
    pen_target = target[:, 1:, 2:5]  # one-hot

    # Trim params to match
    pi = params['pi'][:, :-1]
    mu_x = params['mu_x'][:, :-1]
    mu_y = params['mu_y'][:, :-1]
    sigma_x = params['sigma_x'][:, :-1]
    sigma_y = params['sigma_y'][:, :-1]
    rho = params['rho'][:, :-1]
    pen_logits = params['pen_logits'][:, :-1]

    # Reconstruction loss (negative log likelihood of GMM)
    # Compute PDF for each mixture
    pdf = bivariate_normal_pdf(
        dx.unsqueeze(-1),  # [batch, seq, 1, 1]
        dy.unsqueeze(-1),
        mu_x.unsqueeze(2),  # [batch, seq, 1, M]
        mu_y.unsqueeze(2),
        sigma_x.unsqueeze(2),
        sigma_y.unsqueeze(2),
        rho.unsqueeze(2)
    )

    # Weighted sum over mixtures
    weighted_pdf = (pi.unsqueeze(2) * pdf).sum(dim=-1)

    # Negative log likelihood
    eps = 1e-6
    recon_loss = -torch.log(weighted_pdf.squeeze(-1) + eps)

    # Pen state loss (cross entropy)
    pen_loss = F.cross_entropy(
        pen_logits.reshape(-1, 3),
        pen_target.reshape(-1, 3).argmax(dim=-1),
        reduction='none'
    ).reshape(batch_size, -1)

    # Mask for valid timesteps
    mask = torch.zeros(batch_size, max_len - 1, device=target.device)
    for i, length in enumerate(lengths):
        mask[i, :length-1] = 1

    # Masked mean
    recon_loss = (recon_loss * mask).sum() / mask.sum()
    pen_loss = (pen_loss * mask).sum() / mask.sum()

    return recon_loss + pen_loss, recon_loss.item(), pen_loss.item()


def train(args):
    """Main training loop."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    dataset = QuickDrawDataset(
        args.category,
        max_seq_len=args.max_seq_len,
        data_dir=args.data_dir
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
        num_workers=0
    )

    # Create model
    model = SketchRNNDecoder(
        hidden_size=args.hidden,
        num_mixtures=args.mixtures,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # Training loop
    best_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        total_recon = 0
        total_pen = 0

        for batch_idx, (batch, lengths) in enumerate(dataloader):
            batch = batch.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()

            params, _ = model(batch)
            loss, recon, pen = sketch_loss(params, batch, lengths)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon
            total_pen += pen

        scheduler.step()

        avg_loss = total_loss / len(dataloader)
        avg_recon = total_recon / len(dataloader)
        avg_pen = total_pen / len(dataloader)

        print(f"Epoch {epoch+1}/{args.epochs}: loss={avg_loss:.4f} "
              f"(recon={avg_recon:.4f}, pen={avg_pen:.4f})")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(args.output_dir, f"{args.category}_model.pt")
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'args': vars(args),
                'scale': dataset.scale,
                'epoch': epoch
            }, save_path)
            print(f"  Saved model to {save_path}")

        # Generate samples periodically
        if (epoch + 1) % 10 == 0:
            sample = model.sample(max_len=200, temperature=0.4, device=device)
            print(f"  Sample: {len(sample)} strokes")

    return model, dataset.scale


def main():
    parser = argparse.ArgumentParser(description='Train tiny Sketch-RNN decoder')
    parser.add_argument('--category', type=str, default='cat',
                        help='QuickDraw category to train on')
    parser.add_argument('--hidden', type=int, default=128,
                        help='LSTM hidden size')
    parser.add_argument('--mixtures', type=int, default=20,
                        help='Number of GMM mixtures')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout probability')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping')
    parser.add_argument('--max_seq_len', type=int, default=200,
                        help='Maximum sequence length')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Data directory')
    parser.add_argument('--output_dir', type=str, default='models',
                        help='Output directory for models')

    args = parser.parse_args()

    model, scale = train(args)
    print(f"\nTraining complete. Scale factor: {scale}")


if __name__ == '__main__':
    main()
