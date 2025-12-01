import torch
import torch.nn as nn
import os
from tqdm import tqdm
import math
import argparse

# ======================
# 1. Time Embedding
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
# 2. ResNet Block
# ======================
class ResNetBlock(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super(ResNetBlock, self).__init__()
        self.layer1 = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return x + self.layer2(self.layer1(x))

# ======================
# 3. ResNetMLP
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
# 4. Diffusion Param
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
# 5. Reverse Step (p_sample)
# ======================
def p_sample(model, z_t, t, diffusion):
    beta_t = diffusion.betas[t]
    alpha_t = diffusion.alphas[t]
    alpha_cumprod_t = diffusion.alphas_cumprod[t]

    t_batch = torch.full((z_t.size(0),), t, device=z_t.device).long()
    pred_noise = model(z_t, t_batch)

    mean = (z_t - beta_t / torch.sqrt(1 - alpha_cumprod_t) * pred_noise) / torch.sqrt(alpha_t)

    if t > 0:
        noise = torch.randn_like(z_t).cuda()
        return mean + torch.sqrt(beta_t) * noise
    else:
        return mean

# ======================
# 6. Generate Samples
# ======================
def generate_samples(model_path, num_samples, latent_dim, num_timesteps, time_dim, batch_size=64, is_checkpoint=True, save_dir="./generated", hidden_dim=2048, num_blocks=10):
    diffusion = GaussianDiffusion(num_timesteps)
    model = ResNetMLP(latent_dim, time_dim, hidden_dim, num_blocks).cuda()

    if is_checkpoint:
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model weights from checkpoint: {model_path}")
    else:
        model.load_state_dict(torch.load(model_path))
        print(f"Loaded model weights: {model_path}")

    model.eval()

    
    dynamic_save_dir = os.path.join(save_dir, f"ldmgen")
    os.makedirs(dynamic_save_dir, exist_ok=True)

    all_samples = []  # List to store all generated samples

    # Use torch.no_grad() to disable gradient calculation for inference
    with torch.no_grad():  # This will save memory and not track the gradients
        with tqdm(total=(num_samples + batch_size - 1) // batch_size, desc="Generating samples") as pbar:
            for i in range(0, num_samples, batch_size):
                bs = min(batch_size, num_samples - i)
                z_t = torch.randn(bs, latent_dim).cuda()

                for t in reversed(range(num_timesteps)):
                    z_t = p_sample(model, z_t, t, diffusion)

                # Append the generated batch to the list
                all_samples.append(z_t.cpu())

                torch.cuda.empty_cache()  # Clear GPU memory
                pbar.update(1)

    # Concatenate all generated samples into one tensor
    all_samples = torch.cat(all_samples, dim=0)

    # Save the combined samples to disk
    torch.save(all_samples, os.path.join(dynamic_save_dir, "all_generated_samples.pt"))
    print(f"Generated samples saved to: {dynamic_save_dir}")

# ======================
# 7. Main
# ======================
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    
    
    parser.add_argument("--model_path", type=str, default="...", help="Path to the model checkpoint")
    parser.add_argument("--num_samples", type=int, default=7000, help="Number of samples to generate")
    parser.add_argument("--latent_dim", type=int, default=256, help="Dimensionality of the latent space")
    parser.add_argument("--num_timesteps", type=int, default=1000, help="Number of timesteps for the diffusion process")
    parser.add_argument("--time_dim", type=int, default=64, help="Dimensionality of the time embedding")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size for sample generation")
    parser.add_argument("--save_dir", type=str, default="./generated_samples", help="Directory to save the generated samples")
    parser.add_argument("--is_checkpoint", type=bool, default=True, help="Whether to load from a checkpoint or directly from the model") 
    parser.add_argument("--hidden_dim", type=int, default=2048, help="Hidden dimension for the ResNet model")
    parser.add_argument("--num_blocks", type=int, default=10, help="Number of ResNet blocks")

    
    args = parser.parse_args()

    
    generate_samples(
        model_path=args.model_path,
        num_samples=args.num_samples,
        latent_dim=args.latent_dim,
        num_timesteps=args.num_timesteps,
        time_dim=args.time_dim,
        batch_size=args.batch_size,
        is_checkpoint=args.is_checkpoint,
        save_dir=args.save_dir,
        hidden_dim=args.hidden_dim,    
        num_blocks=args.num_blocks     
    )
