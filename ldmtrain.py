import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import math
from tqdm import tqdm
import os
from torch.utils.tensorboard import SummaryWriter
import argparse

# ======================
# 1. time embedding
# ======================
class TimeEmbedding(nn.Module):
    def __init__(self, max_steps, embedding_dim):
        super(TimeEmbedding, self).__init__()
        self.embedding_dim = embedding_dim
        self.max_steps = max_steps

    def forward(self, t):
        t = t.long()
        half_dim = self.embedding_dim // 2
        emb = torch.arange(half_dim, dtype=torch.float32, device=t.device)
        emb = torch.exp(-math.log(10000.0) * emb / half_dim)
        emb = t[:, None] * emb[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


# ======================
# 2.  ResNet Block
# ======================
class ResNetBlock(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super(ResNetBlock, self).__init__()
        self.layer1 = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),  #  SiLU
            nn.Dropout(dropout)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout)  
        )

    def forward(self, x):
        return x + self.layer2(self.layer1(x))


# ======================
# 3.  ResNet-MLP model
# ======================
class ResNetMLP(nn.Module):
    def __init__(self, latent_dim, time_dim, hidden_dim=2048, num_blocks=10, dropout=0.1):
        super(ResNetMLP, self).__init__()
        self.time_embedding = TimeEmbedding(max_steps=1000, embedding_dim=time_dim)
        self.input_layer = nn.Linear(latent_dim + time_dim, hidden_dim)
        self.resnet_blocks = nn.Sequential(*[ResNetBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.output_layer = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, z_t, t):
        t = t.long()
        t_embed = self.time_embedding(t)
        z_t_cat = torch.cat([z_t, t_embed], dim=-1)
        x = self.input_layer(z_t_cat)
        x = self.resnet_blocks(x)
        return self.output_layer(x)


# ======================
# 4. diffusion param
# ======================
class GaussianDiffusion:
    def __init__(self, num_timesteps, beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).cuda()
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)


# ======================
# 5. forward and reverse
# ======================
def q_sample(z_0, t, noise, diffusion):
    sqrt_alpha_cumprod_t = diffusion.sqrt_alphas_cumprod[t].view(-1, 1)
    sqrt_one_minus_alpha_cumprod_t = diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
    return sqrt_alpha_cumprod_t * z_0 + sqrt_one_minus_alpha_cumprod_t * noise


def compute_loss(model, z_0, t, diffusion):
    noise = torch.randn_like(z_0).cuda()
    z_t = q_sample(z_0, t, noise, diffusion)
    t = t.long()
    pred_noise = model(z_t, t)
    return ((noise - pred_noise) ** 2).mean()


# ======================
# 6. dataset
# ======================
class LatentDataset(Dataset):
    def __init__(self, latent_vectors):
        self.latent_vectors = torch.tensor(latent_vectors, dtype=torch.float32)

    def __len__(self):
        return len(self.latent_vectors)

    def __getitem__(self, idx):
        return self.latent_vectors[idx]


# ======================
# 7. train 
# ======================
def train_model(latent_vectors_path, save_model_path, hidden_dim, num_blocks, lr, resume_from_checkpoint=None, total_timesteps=100000):
    latent_vectors = np.load(latent_vectors_path)
    dataset = LatentDataset(latent_vectors)
    data_loader = DataLoader(dataset, batch_size=512, shuffle=True)

    latent_dim = latent_vectors.shape[-1]
    num_timesteps = 1000
    diffusion = GaussianDiffusion(num_timesteps)
    
    model = ResNetMLP(latent_dim, time_dim=64, hidden_dim=hidden_dim, num_blocks=num_blocks).cuda()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    accumulation_steps = 2  # 2

    # loading checkpoint
    start_timestep = 0
    if resume_from_checkpoint:
        checkpoint = torch.load(resume_from_checkpoint)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_timestep = checkpoint['timestep'] + 1
        print(f"Resuming training from timestep {start_timestep}...")

    # Initialize TensorBoard writer
    log_dir = f'proj_log/ldm_results'
    writer = SummaryWriter(log_dir)

    # sum timestep
    for timestep in range(start_timestep, total_timesteps):
        model.train()
        running_loss = 0.0
        for step, z_0 in enumerate(tqdm(data_loader, desc=f"Timestep {timestep + 1}/{total_timesteps}")):
            z_0 = z_0.cuda()
            t = torch.randint(0, num_timesteps, (z_0.size(0),), device=z_0.device)
            loss = compute_loss(model, z_0, t, diffusion) / accumulation_steps

            loss.backward()
            if (step + 1) % accumulation_steps == 0 or (step + 1) == len(data_loader):
                optimizer.step()
                optimizer.zero_grad()

            running_loss += loss.item() * accumulation_steps

        avg_loss = running_loss / len(data_loader)
        print(f"Timestep {timestep + 1}, Loss: {avg_loss:.6f}")

        # Log loss to TensorBoard
        writer.add_scalar('Loss/train', avg_loss, timestep)

        # save checkpoint with parameterized name
        if (timestep + 1) % 10000 == 0:
            checkpoint_file = f"{save_model_path}_timestep{timestep + 1}.pth"
            with torch.no_grad():
                torch.save({
                    'timestep': timestep,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()
                }, checkpoint_file)
            print(f"Checkpoint saved for timestep {timestep + 1} at {checkpoint_file}.")

    # save final model
    final_model_file = f"{save_model_path}_final.pth"
    torch.save(model.state_dict(), final_model_file)
    print(f"Final model saved to {final_model_file}")
    
    # Close TensorBoard writer
    writer.close()


# ======================
# 8. main
# ======================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_vectors_path", type=str, required=True, help="Path to the latent vectors file (npy)")
    parser.add_argument("--save_model_path", type=str, required=True, help="Path to save the trained model")
    parser.add_argument("--hidden_dim", type=int, default=2048, help="Hidden dimension for the model")
    parser.add_argument("--num_blocks", type=int, default=10, help="Number of ResNet blocks")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--total_timesteps", type=int, default=100000, help="Total number of timesteps for training")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to resume from checkpoint (optional)")

    args = parser.parse_args()

    train_model(
        latent_vectors_path=args.latent_vectors_path,
        save_model_path=args.save_model_path,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        lr=args.lr,
        resume_from_checkpoint=args.resume_from_checkpoint,
        total_timesteps=args.total_timesteps
    )
