"""Spatial and temporal neighborhood attention for FastVC inference."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NST(nn.Module):
    def __init__(
        self, d_model=112, spatial_heads=8, spatial_depth=2, patch_size=4, num_frames=3, *, nta_depth=1
    ):
        super().__init__()
        self.patch_size = patch_size
        self.unpatch = HighPrecisionUpsample(d_model, d_model, scale_factor=4)
        self.patch_embed = PatchEmbed(patch_size, in_chans=d_model, embed_dim=d_model)
        self.nat_transformer = NSA(d_model, spatial_depth, spatial_heads)
        self.nta = NTA(d_model, num_frames=num_frames, depth=nta_depth)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Discard parameters from branches that never participated in inference.
        retired = tuple(prefix + name for name in (
            "spatial_transformer.", "temporal_transformer.", "output_proj.",
            "smooth_conv.", "downsample_block.", "fuse.sigma_net.", "fuse.extractor.",
        ))
        for key in tuple(state_dict):
            if key.startswith(retired):
                del state_dict[key]

        # Upgrade checkpoints saved before the temporal layers were grouped into blocks.
        aliases = {"fuse.": "nta.layers.0.attn.", "norm.": "nta.layers.0.norm."}
        for index in range(len(self.nta.layers) - 1):
            old = f"extra_nta_layers.{index}."
            new = f"nta.layers.{index + 1}."
            aliases[old + "attention."] = new + "attn."
            aliases[old + "norm."] = new + "norm."

        for old, new in aliases.items():
            old_prefix = prefix + old
            for key in tuple(state_dict):
                if key.startswith(old_prefix):
                    new_key = prefix + new + key[len(old_prefix):]
                    if new_key not in state_dict:
                        state_dict[new_key] = state_dict.pop(key)

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, features):
        """Fuse B x T x C x H x W features into a single B x C x H x W map."""
        h = features.shape[-2] // self.patch_size
        w = features.shape[-1] // self.patch_size
        tokens = self.patch_embed(features)
        spatial_tokens = self.nat_transformer(tokens, h, w)
        temporal_tokens = spatial_tokens.permute(0, 2, 1, 3)
        fused = self.nta(temporal_tokens, h, w)
        return self.unpatch(fused, h, w)


class HighPrecisionUpsample(nn.Module):
    """Restore the feature map with PixelShuffle and convolutional refinement."""

    def __init__(self, in_channels, out_channels, scale_factor):
        super().__init__()
        expanded_channels = out_channels * scale_factor**2
        self.expand_conv = nn.Conv2d(in_channels, expanded_channels, kernel_size=1)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.refine_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tokens, h, w):
        batch, _, channels = tokens.shape
        grid = tokens.view(batch, h, w, channels).permute(0, 3, 1, 2).contiguous()
        grid = self.expand_conv(grid)
        grid = self.pixel_shuffle(grid)
        return self.refine_conv(grid)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size, in_chans, embed_dim, max_patches=4096):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, features):
        batch, frames, channels, height, width = features.shape
        features = features.reshape(batch * frames, channels, height, width)
        tokens = self.proj(features).flatten(2).transpose(1, 2)
        num_patches = tokens.shape[1]
        tokens = tokens + self.pos_embed[:, :num_patches, :]
        return tokens.reshape(batch, frames, num_patches, -1)


class NSA(nn.Module):
    """Apply neighborhood attention within each frame."""

    def __init__(self, dim, depth, heads):
        super().__init__()
        self.layers = nn.ModuleList(NSABlock(dim, heads) for _ in range(depth))

    def forward(self, tokens, h, w):
        for layer in self.layers:
            tokens = layer(tokens, h, w)
        return tokens


class NSABlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpatialAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, tokens, h, w):
        tokens = tokens + self.attn(self.norm1(tokens), h, w)
        return tokens + self.mlp(self.norm2(tokens))


class SpatialAttention(nn.Module):
    """Attend from each patch to its 3 x 3 neighborhood within a frame."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.scale = self.head_dim**-0.5
        self.out_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)
        self.gate = GatedProjection(dim)

    def forward(self, tokens, h, w):
        batch, frames, patches, channels = tokens.shape
        grid = tokens.reshape(batch * frames, h, w, channels).permute(0, 3, 1, 2)
        grid = F.pad(grid, (1, 1, 1, 1), mode="reflect")
        neighbors = F.unfold(grid, kernel_size=3, stride=1)
        neighbors = neighbors.reshape(batch * frames, channels, 9, patches).permute(0, 3, 2, 1)

        q = self.q_proj(tokens.unsqueeze(3))
        q = q.reshape(batch, frames, patches, 1, self.heads, self.head_dim).permute(0, 1, 2, 4, 3, 5)
        k = self.k_proj(neighbors)
        k = k.reshape(batch, frames, patches, 9, self.heads, self.head_dim).permute(0, 1, 2, 4, 3, 5)
        v = self.v_proj(neighbors)
        v = v.reshape(batch, frames, patches, 9, self.heads, self.head_dim).permute(0, 1, 2, 4, 3, 5)

        attention = (q @ k.transpose(-1, -2)) * self.scale
        attention = attention.softmax(dim=-1)
        features = attention @ v
        features = features.transpose(3, 4).reshape(batch, frames, patches, 1, channels).squeeze(3)
        return self.proj_drop(self.out_proj(self.gate(features)))


class GatedProjection(nn.Module):
    """Scale the projected features with a learned gate."""

    def __init__(self, dim, reduction_ratio=0.5):
        super().__init__()
        hidden_dim = int(dim * reduction_ratio)
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(dim, dim)

    def forward(self, features):
        weights = self.gate(features)
        return self.proj(features) * weights


class NTA(nn.Module):
    """Stack temporal attention blocks that update the last frame."""

    def __init__(self, dim, num_heads=4, num_frames=3, *, depth=1):
        super().__init__()
        if depth < 1:
            raise ValueError("NTA depth must be at least 1")
        self.layers = nn.ModuleList(
            NTABlock(dim, num_heads, num_frames) for _ in range(depth)
        )

    def forward(self, tokens, h, w):
        context = tokens[:, :, :-1, :]
        target = tokens[:, :, -1, :]
        for index, layer in enumerate(self.layers):
            if index:
                tokens = torch.cat((context, target.unsqueeze(2)), dim=2)
            target = layer(tokens, h, w)
        return target


class NTABlock(nn.Module):
    """Update the target token with a temporal residual connection."""

    def __init__(self, dim, num_heads, num_frames):
        super().__init__()
        self.attn = TemporalAttention(dim, num_heads, num_frames)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens, h, w):
        return self.norm(self.attn(tokens, h, w) + tokens[:, :, -1, :])


class TemporalAttention(nn.Module):
    """Fuse last-frame queries with spatial neighborhoods from all frames."""

    def __init__(self, dim, num_heads=4, num_frames=3):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_frames = num_frames
        self.scale = self.head_dim**-0.5
        self.gate = GatedProjection(dim)
        self.q_proj = nn.Linear(9 * dim, dim, bias=False)
        self.k_proj = nn.Linear(9 * dim, dim, bias=False)
        self.v_proj = nn.Linear(9 * dim, dim, bias=False)
        self.gaussian_sigma = nn.Parameter(torch.ones(1) * 0.8)
        self.out_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)

    def get_patch_neighbors(self, tokens, h, w):
        batch, patches, frames, channels = tokens.shape
        grid = tokens.permute(0, 2, 3, 1).reshape(batch * frames, channels, h, w)
        grid = F.pad(grid, (1, 1, 1, 1), mode="replicate")
        neighbors = F.unfold(grid, kernel_size=3, stride=1)
        return neighbors.reshape(batch, frames, channels * 9, patches).permute(0, 3, 1, 2)

    def get_gaussian_prior(self, device):
        distance = torch.arange(self.num_frames - 1, -1, -1, device=device).float()
        sigma = self.gaussian_sigma.clamp(min=0.2)
        weights = torch.exp(-(distance**2) / (2 * sigma**2))
        weights = weights / (weights.sum() + 1e-6)
        return weights.reshape(1, 1, 1, self.num_frames)

    def forward(self, tokens, h, w):
        batch, patches, frames, channels = tokens.shape
        neighbors = self.get_patch_neighbors(tokens, h, w)

        q = self.q_proj(neighbors[:, :, -1:, :])
        q = q.reshape(batch, patches, 1, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj(neighbors)
        k = k.reshape(batch, patches, frames, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj(neighbors)
        v = v.reshape(batch, patches, frames, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        attention = (q @ k.transpose(-1, -2)) * self.scale
        attention = attention.softmax(dim=-1)
        attention = attention * self.get_gaussian_prior(q.device).unsqueeze(-2)
        attention = attention / (attention.sum(dim=-1, keepdim=True) + 1e-6)
        features = (attention @ v).transpose(2, 3).reshape(batch, patches, channels)
        return self.proj_drop(self.out_proj(self.gate(features)))
