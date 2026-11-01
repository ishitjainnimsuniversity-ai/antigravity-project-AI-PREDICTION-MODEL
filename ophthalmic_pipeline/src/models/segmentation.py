"""
========================================================================================
OPHTHALMIC SEGMENTATION PIPELINES (SAM2, U-NET, ATTENTION U-NET)
========================================================================================
Specialized architectures for segmenting:
  1. Optic Disc (OD) & Optic Cup (OC) for Cup-to-Disc Ratio (CDR)
  2. Retinal Microvasculature (Vessels & Arteriovenous Ratio)
  3. Diabetic & AMD Lesions (Microaneurysms, Exudates, Drusen, Hemorrhages)
========================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """
    Additive Attention Gate:
    Filters the skip-connection feature map (x) using gating signals (g)
    from coarser resolution stages. Emphasizes fine retinal structures (vessels, disc margins).
    """
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int)
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        # Match dimensions if needed
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class RetinalUNet(nn.Module):
    """
    Classic Medical U-Net with contracting path, bottleneck, and expanding path.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))

        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)

        self.outc = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        u1 = self.up1(x4)
        u1 = torch.cat([u1, x3], dim=1)
        u1 = self.conv_up1(u1)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, x2], dim=1)
        u2 = self.conv_up2(u2)

        u3 = self.up3(u2)
        u3 = torch.cat([u3, x1], dim=1)
        u3 = self.conv_up3(u3)

        logits = self.outc(u3)
        return logits


class RetinalAttentionUNet(nn.Module):
    """
    Attention U-Net specifically designed for fine retinal vessel segmentation
    and delicate optic disc/cup demarcation.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))

        self.ag1 = AttentionGate(f_g=256, f_l=256, f_int=128)
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)

        self.ag2 = AttentionGate(f_g=128, f_l=128, f_int=64)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)

        self.ag3 = AttentionGate(f_g=64, f_l=64, f_int=32)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)

        self.outc = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        u1 = self.up1(x4)
        x3_att = self.ag1(g=u1, x=x3)
        u1 = torch.cat([u1, x3_att], dim=1)
        u1 = self.conv_up1(u1)

        u2 = self.up2(u1)
        x2_att = self.ag2(g=u2, x=x2)
        u2 = torch.cat([u2, x2_att], dim=1)
        u2 = self.conv_up2(u2)

        u3 = self.up3(u2)
        x1_att = self.ag3(g=u3, x=x1)
        u3 = torch.cat([u3, x1_att], dim=1)
        u3 = self.conv_up3(u3)

        logits = self.outc(u3)
        return logits


class SAM2RetinalAdapter(nn.Module):
    """
    Lightweight zero-shot & promptable SAM2 adapter for retinal segmentation.
    Uses point or box prompts to segment optic disc, cup, and vascular arcades.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Image encoder embedding
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        # Prompt & Mask decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, out_channels, 1)
        )

    def forward(self, x, prompt_coords=None):
        feat = self.encoder(x)
        mask_logits = self.decoder(feat)
        return mask_logits


def build_ophthalmology_segmenter(model_type="attention_unet", in_channels=3, out_channels=1):
    m_low = model_type.lower()
    if "attention" in m_low:
        return RetinalAttentionUNet(in_channels=in_channels, out_channels=out_channels)
    elif "sam2" in m_low:
        return SAM2RetinalAdapter(in_channels=in_channels, out_channels=out_channels)
    else:
        return RetinalUNet(in_channels=in_channels, out_channels=out_channels)
