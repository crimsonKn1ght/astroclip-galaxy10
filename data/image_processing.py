from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor


RGB_SCALES = {
    "u": (2, 1.5),
    "g": (2, 6.0),
    "r": (1, 3.4),
    "i": (0, 1.0),
    "z": (0, 2.2),
}


def _center_crop_tensor(image: torch.Tensor, size: int) -> torch.Tensor:
    _, height, width = image.shape
    if height < size or width < size:
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0),
            size=(max(height, size), max(width, size)),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        _, height, width = image.shape

    top = (height - size) // 2
    left = (width - size) // 2
    return image[:, top : top + size, left : left + size]


def _pil_to_unit_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def decals_to_rgb(
    image: torch.Tensor,
    bands: list[str] | None = None,
    m: float = 0.03,
    Q: float = 20.0,
) -> torch.Tensor:
    """Convert native Legacy Survey g/r/z flux planes to AstroCLIP RGB tensors."""
    bands = bands or ["g", "r", "z"]
    squeeze = image.ndim == 3
    if squeeze:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[1] != len(bands):
        raise ValueError(
            f"Expected image shape (3,H,W) or (B,3,H,W), got {tuple(image.shape)}"
        )

    axes, scales = zip(*[RGB_SCALES[bands[i]] for i in range(len(bands))])
    scales = torch.tensor(
        [scales[i] for i in axes],
        dtype=torch.float32,
        device=image.device,
    )
    image = image.movedim(1, -1).flip(-1)
    intensity = torch.sum(torch.clamp(image * scales + m, min=0), dim=-1) / len(bands)
    f_intensity = torch.arcsinh(Q * intensity) / np.sqrt(Q)
    intensity = intensity + (intensity == 0.0) * 1e-6
    image = (image * scales + m) * (f_intensity / intensity).unsqueeze(-1)
    image = torch.clamp(image, 0, 1).movedim(-1, 1)
    return image.squeeze(0) if squeeze else image


class AstroCLIPImageProcessor:
    """Small processor object matching the repo's CLIP processor call site."""

    backend = "astroclip"

    def __init__(self, image_size: int = 144, image_mode: str = "png_rgb"):
        if image_mode not in {"png_rgb", "native_grz"}:
            raise ValueError("image_mode must be 'png_rgb' or 'native_grz'")
        self.image_size = int(image_size)
        self.image_mode = image_mode

    def process_path(self, image_path: str) -> torch.Tensor:
        if self.image_mode == "native_grz":
            image = self._load_native_grz(image_path)
            image = decals_to_rgb(image)
        else:
            image = _pil_to_unit_tensor(Image.open(image_path))
        return _center_crop_tensor(image.float(), self.image_size)

    def __call__(self, images: Any, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        if isinstance(images, (str, Path)):
            pixel_values = self.process_path(str(images))
        elif isinstance(images, Image.Image):
            pixel_values = _center_crop_tensor(
                _pil_to_unit_tensor(images).float(),
                self.image_size,
            )
        else:
            tensor = torch.as_tensor(images, dtype=torch.float32)
            if tensor.ndim == 3 and tensor.shape[-1] == 3:
                tensor = tensor.permute(2, 0, 1)
            if tensor.max() > 1.0:
                tensor = tensor / 255.0
            pixel_values = _center_crop_tensor(tensor, self.image_size)

        if return_tensors != "pt":
            raise ValueError("AstroCLIPImageProcessor only supports return_tensors='pt'")
        return {"pixel_values": pixel_values.unsqueeze(0)}

    @staticmethod
    def _load_native_grz(image_path: str) -> torch.Tensor:
        path = Path(image_path)
        suffix = path.suffix.lower()
        if suffix == ".npy":
            array = np.load(path)
        elif suffix == ".npz":
            data = np.load(path)
            key = "image" if "image" in data else "grz" if "grz" in data else data.files[0]
            array = data[key]
        elif suffix in {".pt", ".pth"}:
            array = torch.load(path, map_location="cpu", weights_only=True)
        else:
            raise ValueError(
                "native_grz mode expects .npy, .npz, .pt, or .pth files containing "
                "three Legacy Survey flux bands."
            )

        tensor = torch.as_tensor(array, dtype=torch.float32)
        if tensor.ndim == 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"Expected native g/r/z tensor shape (3,H,W), got {tuple(tensor.shape)}")
        return tensor.contiguous()


def processor_image_size(image_processor: Any) -> int:
    if hasattr(image_processor, "image_size"):
        return int(image_processor.image_size)
    crop_size = getattr(image_processor, "crop_size", None)
    if isinstance(crop_size, dict):
        return int(crop_size.get("height") or crop_size.get("shortest_edge") or 224)
    if isinstance(crop_size, int):
        return crop_size
    size = getattr(image_processor, "size", None)
    if isinstance(size, dict):
        return int(size.get("height") or size.get("shortest_edge") or 224)
    if isinstance(size, int):
        return size
    return 224


def load_and_process_image(
    image_path: str, image_processor: CLIPImageProcessor
) -> "torch.Tensor":
    if hasattr(image_processor, "process_path"):
        return image_processor.process_path(image_path)
    image = Image.open(image_path).convert("RGB")
    processed = image_processor(images=image, return_tensors="pt")
    return processed["pixel_values"].squeeze(0)  # (3, 224, 224)
