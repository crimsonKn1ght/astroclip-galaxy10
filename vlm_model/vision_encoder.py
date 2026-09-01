from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor

from .utils import freeze_module
from data.image_processing import AstroCLIPImageProcessor


class CLIPVisionEncoder(nn.Module):

    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        select_layer: int = -2,
        select_feature: str = "patch",
    ):
        super().__init__()
        self.select_layer = select_layer
        self.select_feature = select_feature

        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.image_processor = CLIPImageProcessor.from_pretrained(model_name)
        freeze_module(self.model)

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    @property
    def num_patches(self) -> int:
        return (self.model.config.image_size // self.model.config.patch_size) ** 2

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.model(
            pixel_values=images,
            output_hidden_states=True,
        )
        features = outputs.hidden_states[self.select_layer]

        if self.select_feature == "patch":
            features = features[:, 1:, :]  # drop CLS token → (B, 256, 1024)

        return features


# How patch tokens are pulled out of the frozen DINOv2 backbone.
#
#   "dinov2"    - the backbone's own ``forward_features()``: prepends the CLS token, ADDS THE
#                 POSITIONAL EMBEDDINGS, runs the blocks, then strips CLS/register tokens off the
#                 normed output. This is the path the backbone was pretrained with (AstroDINO is a
#                 DINOv2 run), so each patch token knows where in the image it came from.
#
#   "astroclip" - reproduces AstroCLIP's ``ImageHead.forward`` verbatim
#                 (``patch_embed -> blocks -> norm``). Upstream never adds the positional
#                 embeddings on this path, so the token sequence is permutation-invariant: the
#                 blocks cannot tell a spiral arm's position from any other patch's. AstroCLIP
#                 pools the tokens with cross-attention immediately afterwards, which is largely
#                 order-insensitive, so it matters much less there than it does here, where the
#                 tokens are handed to the LLM as a sequence. Kept so the released AstroCLIP
#                 embedding space can be reproduced exactly.
#
# Default is "dinov2": morphology (barred vs. edge-on vs. loose spiral) is a spatial judgement, so
# dropping position throws away the signal the task depends on.
BACKBONE_FORWARD_MODES = ("dinov2", "astroclip")


class AstroCLIPVisionEncoder(nn.Module):
    """Frozen AstroCLIP image tower that exposes pre-pooling ViT patch tokens.

    AstroCLIP's public image forward returns a single cross-attention pooled embedding. The VLM
    connector expects a CLIP-like token sequence, so this wrapper taps the image tower's frozen
    DINOv2 backbone before that pooling step. ``backbone_forward`` selects how (see
    ``BACKBONE_FORWARD_MODES``).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model_name: str = "polymathic-ai/astroclip",
        image_size: int = 144,
        num_patches: int = 144,
        feature: str = "patch_tokens",
        image_mode: str = "png_rgb",
        backbone_forward: str = "dinov2",
    ):
        super().__init__()
        if feature != "patch_tokens":
            raise ValueError(
                "AstroCLIPVisionEncoder currently supports feature='patch_tokens' only."
            )
        if backbone_forward not in BACKBONE_FORWARD_MODES:
            raise ValueError(
                f"backbone_forward must be one of {BACKBONE_FORWARD_MODES}, "
                f"got {backbone_forward!r}."
            )
        self.backbone_forward = backbone_forward

        self.model_name = model_name
        self.checkpoint_path = self._resolve_checkpoint(checkpoint_path, model_name)
        self.image_size = int(image_size)
        self._num_patches = int(num_patches)
        self.feature = feature

        try:
            from astroclip.models import AstroClipModel
        except ImportError as exc:
            raise ImportError(
                "AstroCLIP support requires the AstroCLIP package and its DINOv2 "
                "dependency. Install the optional AstroCLIP dependencies documented "
                "in requirements.txt."
            ) from exc

        self.model = AstroClipModel.load_from_checkpoint(
            checkpoint_path=self.checkpoint_path
        )
        freeze_module(self.model)
        self.image_processor = AstroCLIPImageProcessor(
            image_size=self.image_size,
            image_mode=image_mode,
        )

    @staticmethod
    def _resolve_checkpoint(
        checkpoint_path: Optional[str],
        model_name: str,
    ) -> str:
        if checkpoint_path and Path(checkpoint_path).exists():
            return str(Path(checkpoint_path))

        if checkpoint_path and checkpoint_path.startswith("hf://"):
            repo_and_file = checkpoint_path[5:]
            repo_id, filename = repo_and_file.rsplit("/", 1)
        elif checkpoint_path and "/" in checkpoint_path and checkpoint_path.endswith(".ckpt"):
            repo_id, filename = checkpoint_path.rsplit("/", 1)
        else:
            repo_id = checkpoint_path or model_name
            filename = "astroclip.ckpt"

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Downloading AstroCLIP checkpoints requires huggingface_hub."
            ) from exc

        return hf_hub_download(repo_id=repo_id, filename=filename)

    @property
    def hidden_size(self) -> int:
        return 1024

    @property
    def num_patches(self) -> int:
        return self._num_patches

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        backbone = self.model.image_encoder.backbone

        if self.backbone_forward == "dinov2":
            # forward_features() handles CLS + positional embeddings and returns the patch tokens
            # with CLS/registers already sliced off.
            features = backbone.forward_features(images)["x_norm_patchtokens"]
        else:
            # Verbatim AstroCLIP ImageHead.forward: no CLS, no positional embeddings.
            features = backbone.patch_embed(images)
            for block in backbone.blocks:
                features = block(features)
            features = backbone.norm(features)

        expected = (images.shape[0], self.num_patches, self.hidden_size)
        if tuple(features.shape) != expected:
            raise RuntimeError(
                f"AstroCLIP patch token shape mismatch: got {tuple(features.shape)}, "
                f"expected {expected}."
            )
        return features


# Backward-compatible name for existing imports/configs.
VisionEncoder = CLIPVisionEncoder


def build_vision_encoder(config: dict) -> nn.Module:
    encoder_type = str(config.get("type", "clip")).lower()
    if encoder_type == "clip":
        return CLIPVisionEncoder(
            model_name=config.get("model_name", "openai/clip-vit-large-patch14"),
            select_layer=config.get("select_layer", -2),
            select_feature=config.get("select_feature", "patch"),
        )
    if encoder_type == "astroclip":
        return AstroCLIPVisionEncoder(
            checkpoint_path=config.get("checkpoint_path"),
            model_name=config.get("model_name", "polymathic-ai/astroclip"),
            image_size=config.get("image_size", 144),
            num_patches=config.get("num_patches", 144),
            feature=config.get("feature", "patch_tokens"),
            image_mode=config.get("image_mode", "png_rgb"),
            backbone_forward=config.get("backbone_forward", "dinov2"),
        )
    raise ValueError(f"Unsupported vision_encoder.type={encoder_type!r}")
