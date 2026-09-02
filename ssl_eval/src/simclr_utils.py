# SimCLR pieces shared by 02 (ResNet-18) and 03 (DINOv2) training notebooks.
#
# Last modified: 260902
#
# Holds the spec-mandated pieces that must be IDENTICAL across E2/E3/E6 so the
# comparison isolates initialisation x adaptation, not augmentation differences:
#   - the line-art augmentation pipeline (spec section 1.1: small affine,
#     1 px dilate/erode, mild noise, background-context paste;
#     NO colour jitter / flips / blur / aggressive crops)
#   - the two-view pair dataset
#   - the InfoNCE (NT-Xent) loss + its init sanity value log(2N-1)
#   - one generic training loop (AdamW + cosine, per spec)
#   - the tutorial17 STL10 ResNet-18 builder/loader (E3/E4 start from it)

import random

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset

from common import ROOT, CROPS_DIR

STL10_CKPT = ROOT / "saved_models" / "tutorial17" / "SimCLR.ckpt"


# ------------------------------------------------------------------ augmentations

class LineArtAugment:
    """One augmented view of a crop, tuned for CAD line art (spec 1.1).

    PIL-space steps run at the crop's native resolution (so 'dilate/erode 1 px'
    really means one pixel of the drawing, not one pixel after resizing):
      1. background-context paste (p_paste): the symbol region is pasted onto a
         different random crop's drawing patch -> teaches background invariance
      2. small affine: rotation +-15 deg, translation <=8%, scale 0.8-1.2,
         white fill (drawings live on white)
      3. line-thickness jitter: 3x3 min-filter (erode) or max-filter (dilate), p=0.3
    Tensor-space: resize to img_size, ToTensor, mild Gaussian noise (p=0.5,
    sigma=0.02 ~ render/resample noise), normalise.
    """

    def __init__(self, img_size, mean, std, paste_bank=None, p_paste=0.3):
        # paste_bank: list of (crop_file, (sx1, sy1, sx2, sy2)) - symbol box in
        # crop-pixel coords, from the crop index
        self.paste_bank = paste_bank
        self.p_paste = p_paste if paste_bank else 0.0
        self.affine = transforms.RandomAffine(
            degrees=15, translate=(0.08, 0.08), scale=(0.8, 1.2), fill=255)
        self.finish = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(mean, std)

    def __call__(self, img, sym_box):
        if random.random() < self.p_paste:
            img = self._paste_background(img, sym_box)
        img = self.affine(img)
        r = random.random()
        if r < 0.15:
            img = img.filter(ImageFilter.MinFilter(3))     # erode: thinner lines
        elif r < 0.30:
            img = img.filter(ImageFilter.MaxFilter(3))     # dilate: thicker lines
        x = self.finish(img)
        if random.random() < 0.5:
            x = (x + 0.02 * torch.randn_like(x)).clamp(0, 1)
        return self.normalize(x)

    def _paste_background(self, img, sym_box):
        other_file, _ = random.choice(self.paste_bank)
        bg = Image.open(CROPS_DIR / other_file).convert("RGB").resize(img.size)
        sx1, sy1, sx2, sy2 = [int(v) for v in sym_box]
        bg.paste(img.crop((sx1, sy1, sx2, sy2)), (sx1, sy1))
        return bg


class SimCLRPairDataset(Dataset):
    """Two independently augmented views per crop; labels are never used."""

    def __init__(self, df, augment):
        self.files = [CROPS_DIR / f for f in df["crop_file"]]
        self.sym = df[["sx1", "sy1", "sx2", "sy2"]].to_numpy()
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.augment(img, self.sym[i]), self.augment(img, self.sym[i])


# ------------------------------------------------------------------ loss

def info_nce(feats, temperature):
    """NT-Xent. feats = [view1; view2] stacked (2N, d), projection-head outputs.
    At init with random features the loss should be ~ log(2N-1)."""
    feats = F.normalize(feats, dim=1)
    n2 = feats.shape[0]
    sim = feats @ feats.T / temperature
    sim.fill_diagonal_(-torch.inf)
    n = n2 // 2
    target = torch.arange(n2, device=feats.device).roll(n)   # view i <-> i+n
    return F.cross_entropy(sim, target)


# ------------------------------------------------------------------ training loop

def train_simclr(model, loader, epochs, lr, temperature, device, weight_decay=1e-4,
                 log_every=10, param_groups=None):
    """Raw-PyTorch SimCLR loop (spec 1.1): AdamW + cosine schedule to zero.
    Only parameters with requires_grad=True are optimised, so partial freezing is
    decided by the caller. `param_groups` (optional, AdamW format) lets E6 give the
    unfrozen DINOv2 blocks a lower lr than the fresh head; `lr` is the default.
    Returns the per-epoch mean loss history."""
    params = param_groups or [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    model.to(device)
    history = []
    for ep in range(epochs):
        model.train()
        losses = []
        for v1, v2 in loader:
            x = torch.cat([v1, v2]).to(device, non_blocking=True)
            loss = info_nce(model(x), temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        if ep == 0 or (ep + 1) % log_every == 0:
            print(f"  epoch {ep + 1:3d}/{epochs}  loss {history[-1]:.4f}")
    return history


# ------------------------------------------------------------------ ResNet-18 (E2/E3/E4)

def build_simclr_resnet18(hidden_dim=128):
    """tutorial17 architecture: torchvision resnet18, fc replaced by the 2-layer
    projection head Linear(512->4h) -> ReLU -> Linear(4h->h)."""
    net = torchvision.models.resnet18(weights=None, num_classes=4 * hidden_dim)
    net.fc = nn.Sequential(net.fc, nn.ReLU(inplace=True),
                           nn.Linear(4 * hidden_dim, hidden_dim))
    return net


def load_stl10_resnet18():
    """The frozen UvA tutorial17 STL10 checkpoint -> (model, hidden_dim).
    hidden_dim is read from the checkpoint hparams AND the weight shape and the
    two must agree (cross-checked, not hardcoded)."""
    ckpt = torch.load(STL10_CKPT, map_location="cpu", weights_only=False)
    h_meta = ckpt["hyper_parameters"]["hidden_dim"]
    h_shape = ckpt["state_dict"]["convnet.fc.2.weight"].shape[0]
    if h_meta != h_shape:
        raise ValueError(f"hidden_dim mismatch: hparams={h_meta} weights={h_shape}")
    model = build_simclr_resnet18(h_meta)
    state = {k[len("convnet."):]: v for k, v in ckpt["state_dict"].items()
             if k.startswith("convnet.")}
    model.load_state_dict(state, strict=True)
    return model, h_meta


def resnet18_backbone_features(model):
    """Return a copy-free eval wrapper: same model, fc bypassed -> 512-d backbone
    output (the SimCLR projection head is discarded at eval by design, spec 1)."""
    fc = model.fc

    def forward(x):
        model.fc = nn.Identity()
        try:
            return model(x)
        finally:
            model.fc = fc
    return forward
