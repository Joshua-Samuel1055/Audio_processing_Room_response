import os
import json
import copy
import random
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import soundfile as sf
import pandas as pd
from tqdm import tqdm

# Optional GMACs (safe if thop missing)
try:
    from thop import profile
    _HAS_THOP = True
except Exception:
    _HAS_THOP = False

# ============================================================
# Config (you asked for these)
# ============================================================
epochs_per_day = 150
total_epochs = 325

# Fresh training with new filenames to avoid clashes
BEST_PATH = "tinyfins_best.pth"
CKPT_PATH = "tinyfins_checkpoint.json"

# ============================================================
# Audio backend + warnings (keep quiet to avoid crash)
# ============================================================
torchaudio.set_audio_backend("sox_io")
warnings.filterwarnings("ignore", message=".*set_audio_backend has been deprecated.*")
warnings.filterwarnings("ignore", message=".*dispatcher enabled.*")
warnings.filterwarnings("ignore", message=".*torchaudio.load_with_torchcodec.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*A window was not provided.*", category=UserWarning)

# ============================================================
# Safe audio loader (torchaudio + soundfile fallback)
# ============================================================
def safe_load_audio(path):
    try:
        wav, sr = torchaudio.load(path)
    except Exception:
        data, sr = sf.read(path, dtype="float32")
        if data.ndim == 1:
            wav = torch.tensor(data).unsqueeze(0)
        else:
            wav = torch.tensor(data).T
    return wav, sr

# ============================================================
# Dataset with (optional) augmentation
# ============================================================
class RIRDataset(Dataset):
    def __init__(self, csv_path, augment=True, sample_len=8000):
        self.data = pd.read_csv(csv_path)
        self.augment = augment
        self.sample_len = sample_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        wav_path, rir_path = row["wav"], row["rir"]

        wav, sr = safe_load_audio(wav_path)
        rir, _ = safe_load_audio(rir_path)

        # mono
        wav = wav.mean(0, keepdim=True)
        rir = rir.mean(0, keepdim=True)

        wav = self._fix_length(wav, self.sample_len)
        rir = self._fix_length(rir, self.sample_len)

        if self.augment:
            wav = self._augment(wav)

        return wav, rir

    def _fix_length(self, x, length):
        if x.size(1) > length:
            x = x[:, :length]
        elif x.size(1) < length:
            x = F.pad(x, (0, length - x.size(1)))
        return x

    def _augment(self, x):
        if random.random() < 0.6:
            x = x + torch.randn_like(x) * 0.005
        if random.random() < 0.6:
            x = x * random.uniform(0.7, 1.3)
        if random.random() < 0.6:
            x = torch.roll(x, shifts=random.randint(-100, 100), dims=1)
        return x

# ============================================================
# U-Net Tiny + FINS-Lite (optimized < 50 GMAC)
#   - depthwise-separable conv blocks
#   - trimmed FINS branches
# ============================================================
class DWConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, dilation=1):
        super().__init__()
        pad = (kernel // 2) * dilation
        self.dw = nn.Conv1d(in_ch, in_ch, kernel, stride=stride, padding=pad,
                            dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)

class FINSBlockLite(nn.Module):
    def __init__(self, ch, dilations=(1, 4)):
        super().__init__()
        self.branches = nn.ModuleList([
            DWConvBlock(ch, ch, kernel=3, dilation=d) for d in dilations
        ])
        self.mix = nn.Conv1d(len(dilations) * ch, ch, kernel_size=1, bias=False)

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        y = torch.cat(feats, dim=1)
        y = self.mix(y)
        return y + x

class UNetTiny_FINSLite(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_ch=12):
        super().__init__()
        # Encoder
        self.enc1 = DWConvBlock(in_ch, base_ch)
        self.enc2 = DWConvBlock(base_ch, base_ch * 2, stride=2)
        self.enc3 = DWConvBlock(base_ch * 2, base_ch * 4, stride=2)
        # Bottleneck
        self.bottleneck = nn.Sequential(
            FINSBlockLite(base_ch * 4, dilations=(1, 4)),
            FINSBlockLite(base_ch * 4, dilations=(1, 4)),
        )
        # Decoder
        self.up2  = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.dec2 = DWConvBlock(base_ch * 4, base_ch * 2)
        self.up1  = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1)
        self.dec1 = DWConvBlock(base_ch * 2, base_ch)
        # Output
        self.out_conv = nn.Conv1d(base_ch, out_ch, kernel_size=5, padding=2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b  = self.bottleneck(e3)
        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return self.out_conv(d1)

# ============================================================
# Loss (Magnitude + Phase)
# ============================================================
class MagPhaseLoss(nn.Module):
    def forward(self, pred, target):
        pred_spec = torch.stft(pred.squeeze(1), n_fft=512, return_complex=True)
        targ_spec = torch.stft(target.squeeze(1), n_fft=512, return_complex=True)
        pred_mag, pred_phase = torch.abs(pred_spec), torch.angle(pred_spec)
        targ_mag, targ_phase = torch.abs(targ_spec), torch.angle(targ_spec)
        mag_loss = F.l1_loss(pred_mag, targ_mag)
        phase_loss = F.l1_loss(torch.cos(pred_phase), torch.cos(targ_phase)) + \
                     F.l1_loss(torch.sin(pred_phase), torch.sin(targ_phase))
        return mag_loss + 0.1 * phase_loss

# ============================================================
# GMACs/Params (profile on deepcopy to avoid polluting state_dict)
# ============================================================
def report_gmacs_clean(model, sample_len=16000, device="cuda", limit_gmacs=50.0):
    if not _HAS_THOP:
        print("ℹ️ thop not installed; skipping GMACs report. (pip install thop)")
        return
    m = copy.deepcopy(model).to(device)
    m.eval()
    dummy = torch.randn(1, 1, sample_len).to(device)
    macs, params = profile(m, inputs=(dummy,), verbose=False)
    gmacs = macs / 1e9
    mparams = params / 1e6
    status = "✅ OK" if gmacs <= limit_gmacs else "❌ Too Large"
    print(f"💡 Model Complexity: {gmacs:.2f} GMACs | {mparams:.2f} M Params | {status}")
    if gmacs > limit_gmacs:
        raise RuntimeError(f"Model exceeds GMAC limit! ({gmacs:.2f} > {limit_gmacs})")

# ============================================================
# Training (fresh) with epochs_per_day / total_epochs
# ============================================================
def train_model(csv_path, epochs_per_day=30, total_epochs=325, batch_size=4, lr=1e-3, device="cuda", sample_len=16000):
    # Fresh start: delete old incompatible checkpoints
    for p in [BEST_PATH, CKPT_PATH]:
        if os.path.exists(p):
            try:
                os.remove(p)
                print(f"🗑️ Removed old file: {p}")
            except Exception:
                pass

    dataset = RIRDataset(csv_path, augment=True, sample_len=sample_len)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = UNetTiny_FINSLite().to(device)
    loss_fn = MagPhaseLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Complexity check once (clean)
    report_gmacs_clean(model, sample_len=sample_len, device=device, limit_gmacs=50.0)

    best_loss = float("inf")
    start_epoch = 0

    # Train only the first chunk today
    end_epoch = min(start_epoch + epochs_per_day, total_epochs)

    for epoch in range(start_epoch + 1, end_epoch + 1):
        model.train()
        epoch_loss = 0.0

        for wav, rir in tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}", unit="batch"):
            wav, rir = wav.to(device), rir.to(device)
            pred = model(wav)
            loss = loss_fn(pred, rir)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        print(f"\n📊 Epoch {epoch}/{total_epochs} - Avg Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), BEST_PATH)
            print(f"✅ Saved best model → {BEST_PATH} (Loss: {best_loss:.4f})")

        with open(CKPT_PATH, "w") as f:
            json.dump({"epoch": epoch, "best_loss": best_loss}, f)

    print(f"✅ Finished training chunk: Epochs 1 → {end_epoch}")

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # Point to your train.csv
    csv_path = r"E:\Hackathon\train.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Keep 16k to stay comfortably under 50 GMAC
    train_model(csv_path, epochs_per_day=epochs_per_day, total_epochs=total_epochs,
                batch_size=4, lr=1e-3, device=device, sample_len=16000)
