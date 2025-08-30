import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from thop import profile
import warnings

# Suppress only noisy warnings
warnings.filterwarnings("ignore", message=".*set_audio_backend has been deprecated.*")
warnings.filterwarnings("ignore", message=".*dispatcher enabled.*")
warnings.filterwarnings("ignore", message=".*torchaudio.load_with_torchcodec.*")
warnings.filterwarnings("ignore", message=".*A window was not provided.*")

# ============================================================
# Dataset (no augmentation for validation)
# ============================================================
class RIRDataset(Dataset):
    def __init__(self, csv_path, sample_len=16000):
        self.data = pd.read_csv(csv_path)
        self.sample_len = sample_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        wav_path, rir_path = row["wav"], row["rir"]

        wav, sr = torchaudio.load(wav_path)
        rir, _ = torchaudio.load(rir_path)

        wav = wav.mean(0, keepdim=True)  # mono
        rir = rir.mean(0, keepdim=True)

        wav = self._fix_length(wav, self.sample_len)
        rir = self._fix_length(rir, self.sample_len)
        return wav, rir

    def _fix_length(self, x, length):
        if x.size(1) > length:
            x = x[:, :length]
        elif x.size(1) < length:
            pad = length - x.size(1)
            x = F.pad(x, (0, pad))
        return x

# ============================================================
# Model (same as training)
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, dilation=1):
        super().__init__()
        pad = (kernel // 2) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride, padding=pad, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class FINSBlock(nn.Module):
    def __init__(self, ch, dilations=[1, 2, 4]):
        super().__init__()
        self.branches = nn.ModuleList([ConvBlock(ch, ch, kernel=3, dilation=d) for d in dilations])
        self.mix = nn.Conv1d(len(dilations) * ch, ch, 1)

    def forward(self, x):
        out = [b(x) for b in self.branches]
        out = torch.cat(out, dim=1)
        return self.mix(out) + x

class UNetTiny_FINSLite(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_ch=16):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, stride=2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, stride=2)
        self.bottleneck = nn.Sequential(FINSBlock(base_ch * 4), FINSBlock(base_ch * 4))
        self.up2 = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.out_conv = nn.Conv1d(base_ch, out_ch, kernel_size=5, padding=2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)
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
# Compute GMACs
# ============================================================
def compute_gmacs(model, device="cuda", sample_len=16000):
    dummy = torch.randn(1, 1, sample_len).to(device)
    macs, params = profile(model, inputs=(dummy,), verbose=False)
    gmacs = macs / 1e9
    mparams = params / 1e6
    print(f"💡 Model Complexity: {gmacs:.2f} GMACs | {mparams:.2f} M Params")
    return gmacs, mparams

# ============================================================
# Validation
# ============================================================
def validate(csv_path, model_path, device="cuda"):
    dataset = RIRDataset(csv_path, sample_len=16000)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = UNetTiny_FINSLite().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Complexity once
    compute_gmacs(model, device=device, sample_len=16000)

    loss_fn = MagPhaseLoss()
    total_loss = 0.0

    os.makedirs("predictions", exist_ok=True)

    with torch.no_grad():
        for i, (wav, rir) in enumerate(loader):
            wav, rir = wav.to(device), rir.to(device)
            pred = model(wav)
            loss = loss_fn(pred, rir)
            total_loss += loss.item()

            # Save prediction
            pred_wav = pred.squeeze(0).cpu()
            out_path = f"predictions/pred_{i+1}.wav"
            torchaudio.save(out_path, pred_wav, 16000)

    avg_loss = total_loss / len(loader)
    print(f"✅ Validation Loss: {avg_loss:.4f}")
    print(f"🎵 Predictions saved in: predictions")

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    csv_path = r"E:\Hackathon\val.csv"
    model_path = "rir_best.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validate(csv_path, model_path, device=device)
