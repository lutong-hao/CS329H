"""Shared, deterministic RGB pixels for public teacher images and DPO inputs."""
from __future__ import annotations


RESIZE_PREPROCESSING = "exif-rgb-torch-bilinear-antialias-shortest-edge-center-crop-float32-v1"


def image_tensor(path, resolution=None):
    """Load EXIF-oriented RGB as float32 [1, 3, H, W] pixels in [0, 1].

    An explicit resolution applies the original DPO preprocessing: resize the
    shortest side with bilinear antialiasing, then center crop to a square.
    Source image bytes are never modified. PickScore's own encoder preprocessing
    remains a subsequent, separate operation.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps

    if resolution is not None and (type(resolution) is not int or resolution < 1):
        raise ValueError("Image resolution must be a positive integer or None")
    with Image.open(path) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
    if resolution is not None:
        height, width = tensor.shape[-2:]
        size = ((resolution, int(resolution * width / height)) if height <= width
                else (int(resolution * height / width), resolution))
        tensor = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False,
                               antialias=True)
        top, left = (size[0] - resolution) // 2, (size[1] - resolution) // 2
        tensor = tensor[:, :, top:top + resolution, left:left + resolution]
    return tensor
