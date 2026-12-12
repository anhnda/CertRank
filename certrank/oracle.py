"""Ground truth: g(S) = τ(F(D_x(1_S))) cho mọi mask nhị phân, với classifier torchvision thật.

D_x(z) = z_pixel * x + (1 - z_pixel) * baseline,  z_pixel = z[seg]  (z ∈ {0,1}^n).
Chỉ có semantics NHỊ PHÂN — không phải ground truth liên tục.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image

from .setfn import bits_matrix

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG")


@dataclass
class ModelBundle:
    model: torch.nn.Module
    name: str
    resize: list
    crop: list
    mean: torch.Tensor  # (1,3,1,1) on device
    std: torch.Tensor
    interpolation: object
    categories: list | None
    device: torch.device


def load_model(name: str = "resnet50", device: str = "cuda") -> ModelBundle:
    dev = torch.device(device)
    weights = torchvision.models.get_model_weights(name).DEFAULT
    model = torchvision.models.get_model(name, weights=weights).eval().to(dev)
    pre = weights.transforms()
    mean = torch.tensor(pre.mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(pre.std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    return ModelBundle(model, name, list(pre.resize_size), list(pre.crop_size), mean, std,
                       pre.interpolation, weights.meta.get("categories"), dev)


def load_image(path, bundle: ModelBundle) -> torch.Tensor:
    """Resize + center crop như preset của weights; trả về (3,H,W) trong [0,1] (CHƯA normalize)."""
    img = Image.open(path).convert("RGB")
    t = TF.pil_to_tensor(img)
    t = TF.resize(t, bundle.resize, interpolation=bundle.interpolation, antialias=True)
    t = TF.center_crop(t, bundle.crop)
    return t.float() / 255.0


# ------------------------------------------------------------------- segmentation
def segment_grid(H: int, W: int, rows: int, cols: int) -> torch.Tensor:
    ys = torch.arange(H) * rows // H
    xs = torch.arange(W) * cols // W
    return (ys[:, None] * cols + xs[None, :]).long()


def segment_slic(x: torch.Tensor, n_target: int, n_min: int, n_max: int,
                 compactness: float = 10.0, sigma: float = 1.0, max_tries: int = 40) -> torch.Tensor:
    """SLIC, tự chỉnh n_segments cho đến khi số segment thực tế nằm trong [n_min, n_max]."""
    from skimage.segmentation import slic

    img = (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    k = n_target
    tried = []
    for _ in range(max_tries):
        seg = slic(img, n_segments=k, compactness=compactness, sigma=sigma,
                   start_label=0, channel_axis=-1)
        _, inv = np.unique(seg, return_inverse=True)
        seg = inv.reshape(img.shape[:2])
        cnt = int(seg.max()) + 1
        tried.append((k, cnt))
        if n_min <= cnt <= n_max:
            return torch.from_numpy(seg.astype(np.int64))
        k = k - 1 if cnt > n_max else k + 1
        if k < 2:
            break
    raise RuntimeError(f"SLIC không ra số segment trong [{n_min},{n_max}]; đã thử (n_segments, count) = {tried}")


# ----------------------------------------------------------------------- baseline
def make_baseline(x: torch.Tensor, kind: str, bundle: ModelBundle, blur_sigma: float = 10.0) -> torch.Tensor:
    if kind == "blur":
        k = int(2 * round(3 * blur_sigma) + 1)
        k = min(k, (min(x.shape[1:]) // 2) * 2 - 1)
        return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[blur_sigma, blur_sigma])
    if kind == "mean":
        return x.mean(dim=(1, 2), keepdim=True).expand_as(x).clone()
    if kind == "gray":  # = 0 sau normalize
        return bundle.mean.view(3, 1, 1).cpu().expand_as(x).clone()
    if kind == "black":
        return torch.zeros_like(x)
    raise ValueError(kind)


# --------------------------------------------------------------------- evaluation
def tau_values(logits: torch.Tensor, target: int, tau: str) -> torch.Tensor:
    logits = logits.float()
    if tau == "logit":
        return logits[:, target]
    if tau == "prob":
        return torch.softmax(logits, dim=1)[:, target]
    if tau == "logprob":
        return torch.log_softmax(logits, dim=1)[:, target]
    if tau == "margin":
        other = logits.clone()
        other[:, target] = float("-inf")
        return logits[:, target] - other.max(dim=1).values
    raise ValueError(tau)


@torch.no_grad()
def predict(bundle: ModelBundle, x: torch.Tensor) -> torch.Tensor:
    inp = (x.to(bundle.device)[None] - bundle.mean) / bundle.std
    return bundle.model(inp).float().cpu()[0]


@torch.no_grad()
def evaluate_all_masks(bundle: ModelBundle, x: torch.Tensor, base: torch.Tensor, seg: torch.Tensor,
                       n: int, target: int, tau: str, batch_size: int = 256, amp: bool = False) -> torch.Tensor:
    """Trả về g (float64, độ dài 2^n), g[S] = τ(F(D_x(1_S)))."""
    dev = bundle.device
    x_d = x.to(dev)[None]
    base_d = base.to(dev)[None]
    seg_d = seg.to(dev).long()
    bits = bits_matrix(n).to(torch.float32)
    N = 1 << n
    out = torch.empty(N, dtype=torch.float64)
    for start in range(0, N, batch_size):
        z = bits[start:start + batch_size].to(dev)          # (B, n)
        pix = z[:, seg_d].unsqueeze(1)                       # (B, 1, H, W)
        xm = pix * x_d + (1.0 - pix) * base_d
        inp = (xm - bundle.mean) / bundle.std
        with torch.autocast(device_type=dev.type, enabled=amp):
            logits = bundle.model(inp)
        out[start:start + z.shape[0]] = tau_values(logits, target, tau).double().cpu()
    return out


def save_preview(x: torch.Tensor, seg: torch.Tensor, path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import mark_boundaries

    img = x.permute(1, 2, 0).numpy()
    s = seg.numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(mark_boundaries(img, s))
    for k in range(int(s.max()) + 1):
        ys, xs = np.nonzero(s == k)
        if len(ys):
            ax.text(xs.mean(), ys.mean(), str(k), color="yellow", fontsize=9,
                    ha="center", va="center", weight="bold")
    ax.set_title(title, fontsize=8)
    ax.axis("off")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
