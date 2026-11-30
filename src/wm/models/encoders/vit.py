import torch.nn as nn
from einops import rearrange
from torch import Tensor
from transformers import ViTConfig, ViTModel

VIT_PRESETS: dict[str, dict[str, int]] = {
    "tiny": dict(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768),
    "small": dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536),
    "base": dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072),
}


class HFViTEncoder(nn.Module):
    """HuggingFace ViT encoder returning per-frame CLS embeddings [B, T, D]."""

    def __init__(
        self,
        size: str = "tiny",
        image_size: int = 224,
        patch_size: int = 14,
        num_channels: int = 3,
        add_pooling_layer: bool = False,
        return_all_tokens: bool = False,
    ):
        super().__init__()
        if size not in VIT_PRESETS:
            raise ValueError(f"Unknown ViT size '{size}', choose from {list(VIT_PRESETS)}")

        config = ViTConfig(
            image_size=image_size,
            patch_size=patch_size,
            num_channels=num_channels,
            **VIT_PRESETS[size],
        )
        self.vit = ViTModel(config, add_pooling_layer=add_pooling_layer)
        self.embed_dim = config.hidden_size
        self.return_all_tokens = return_all_tokens

    def forward(self, obs: Tensor) -> Tensor:
        """
        Args:
            obs: [B, T, C, H, W]
        Returns:
            z:   [B, T, D] (or [B, T, N+1, D] if return_all_tokens=True)
        """
        b, t = obs.shape[:2]
        x = rearrange(obs, "b t c h w -> (b t) c h w")
        out = self.vit(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        if self.return_all_tokens:
            return rearrange(out, "(b t) n d -> b t n d", b=b, t=t)
        return rearrange(out[:, 0], "(b t) d -> b t d", b=b, t=t)
