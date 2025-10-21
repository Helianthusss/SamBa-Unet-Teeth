# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2
from torch.utils.checkpoint import checkpoint


class VSSBlock(nn.Module):
    def __init__(self, dim, drop=0.0):
        super().__init__()
        # depthwise conv expects in_channels == dim
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        # LayerNorm will be applied on last dim after permute -> (B,H,W,C)
        self.norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(dim * 4, dim)
        self.drop = nn.Dropout(drop)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        # x: (B, C, H, W)
        residual = x
        x = self.dwconv(x)                               # (B, C, H, W)
        x = x.permute(0, 2, 3, 1)                        # (B, H, W, C)
        x = self.norm(x)                                 # LayerNorm on C
        x = self.linear1(x)
        x = self.act(x)
        x = self.linear2(x)
        x = self.drop(x)
        x = x.permute(0, 3, 1, 2)                        # (B, C, H, W)
        return residual + self.gamma * x


class HOACM(nn.Module):
    def __init__(self, dim, reduction=4):
        """
        Hybrid channel + conv module, expects input channels == dim
        """
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        hidden_dim = max(dim // reduction, 8)
        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)
        self.act = nn.GELU()
        self.sigmoid = nn.Sigmoid()

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.pwconv = nn.Conv2d(dim, dim, kernel_size=1)
        self.norm = nn.BatchNorm2d(dim)

        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        # ensure tensor and float
        if not torch.is_tensor(x):
            raise TypeError("HOACM expects a Tensor input.")
        x = x.float()

        # Channel attention
        max_feat = self.maxpool(x).flatten(1)  # (B, C)
        avg_feat = self.avgpool(x).flatten(1)  # (B, C)
        att = self.fc2(self.act(self.fc1(max_feat + avg_feat)))  # (B, C)
        att = self.sigmoid(att).unsqueeze(-1).unsqueeze(-1)     # (B, C, 1, 1)

        x = x * att

        # Depthwise + pointwise conv
        res = x
        x = self.dwconv(x)
        x = self.act(x)
        x = self.pwconv(x)
        x = self.norm(x)

        return res + self.gamma * x


class DynamicFeatureFusionRefiner(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.1):
        """
        in_ch: channels of input X
        out_ch: channels after spatial conv (and conv-transpose will produce out_ch)
        """
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # channel attention expects input features size = in_ch * 2
        self.fc1 = nn.Linear(in_ch * 2, in_ch, bias=False)
        self.fc2 = nn.Linear(in_ch, in_ch, bias=False)
        self.act = nn.GELU()
        self.sigmoid = nn.Sigmoid()

        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act2 = nn.GELU()

        # upsample the refined spatial features
        self.upconv = nn.ConvTranspose2d(out_ch, out_ch, kernel_size=2, stride=2)
        self.norm_up = nn.BatchNorm2d(out_ch)

        self.drop = nn.Dropout2d(drop)
        self.gamma = nn.Parameter(torch.ones(1, out_ch, 1, 1))

    def forward(self, x):
        # x: (B, in_ch, H, W)
        if not torch.is_tensor(x):
            raise TypeError("DynamicFeatureFusionRefiner expects a Tensor input.")
        x = x.float()
        b, c, h, w = x.shape

        maxp = self.maxpool(x).view(b, c)
        avgp = self.avgpool(x).view(b, c)
        att = torch.cat([maxp, avgp], dim=1)               # (B, 2*c)
        att = self.fc2(self.act(self.fc1(att)))            # (B, c)
        att = self.sigmoid(att).unsqueeze(-1).unsqueeze(-1)  # (B, c, 1, 1)

        x_att = x * att

        # spatial refine -> out_ch
        res = x_att
        x_ref = self.conv(x_att)
        x_ref = self.norm(x_ref)
        x_ref = self.act2(x_ref)
        x_ref = self.drop(x_ref)

        # upsample refined features
        x_up = self.upconv(x_ref)
        x_up = self.norm_up(x_up)
        x_up = self.act2(x_up)

        # upsample original residual to match x_up size then fuse
        res_up = nn.functional.interpolate(res, size=x_up.shape[2:], mode='bilinear', align_corners=False)

        return self.gamma * x_up + res_up

class SAMbaUNet(nn.Module):
    def __init__(
        self,
        sam2_cfg="sam2.1_hiera_t.yaml",
        sam2_ckpt="sam2.1_hiera_tiny.pt",
        dummy_size=(1, 3, 256, 256)
    ):
        """
        Builds model using SAM2 encoder. This initializer runs a single dummy pass
        through the encoder to infer channel sizes for each stage, then builds
        HOACM/VSS/Decoder blocks with matching channel sizes.
        """
        super().__init__()

        # Load encoder (SAM2)
        sam2_model = build_sam2(sam2_cfg, sam2_ckpt)
        sam2_model.eval()
        self.encoder = sam2_model.image_encoder

        # Lấy thiết bị (device) hiện tại của encoder
        try:
            encoder_device = next(self.encoder.parameters()).device
        except StopIteration:
            encoder_device = torch.device("cpu")

        # Hàm unwrap nested lists/tuples trả về bởi encoder
        def unwrap(f):
            while isinstance(f, (list, tuple)):
                if len(f) == 0:
                    raise ValueError("Encoder returned empty list/tuple stage.")
                f = f[0]
            return f

        # Dummy forward để infer số kênh (đưa dummy lên đúng device)
        with torch.no_grad():
            dummy = torch.randn(dummy_size, device=encoder_device)
            feats = self.encoder(dummy)
            feats_list = list(feats.values()) if isinstance(feats, dict) else list(feats)
            feats_list = [unwrap(f) for f in feats_list]
            chs = [int(f.shape[1]) for f in feats_list]

        if len(chs) < 3:
            raise RuntimeError(f"Expected encoder to produce >=3 stages, got {len(chs)}")

        # Gán channel cho từng stage
        c1, c2, c3 = chs[0], chs[1], chs[2]
        c4 = chs[3] if len(chs) > 3 else c3

        # Xây dựng các block
        self.hoacm1 = HOACM(c1)
        self.hoacm2 = HOACM(c2)
        self.hoacm3 = HOACM(c3)
        self.hoacm4 = HOACM(c4)

        # Decoder Blocks
        self.up1 = DynamicFeatureFusionRefiner(c4, c3)
        self.vss1 = VSSBlock(c3)
        self.up2 = DynamicFeatureFusionRefiner(c3, c2)
        self.vss2 = VSSBlock(c2)
        self.up3 = DynamicFeatureFusionRefiner(c2, c1)
        self.vss3 = VSSBlock(c1)
        self.up4 = DynamicFeatureFusionRefiner(c1, c1)
        self.vss4 = VSSBlock(c1)

        self.final = nn.Conv2d(c1, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = x.float()
        
        # Lấy kích thước mục tiêu trước khi encoder có thể làm thay đổi kích thước
        target_h, target_w = x.shape[2:]
        
        # Encoder chạy trong no_grad() và autocast()
        with torch.no_grad(), torch.cuda.amp.autocast():
            feats = self.encoder(x)
        
        feats_list = list(feats.values()) if isinstance(feats, dict) else list(feats)
        
        def unwrap(f):
            while isinstance(f, (list, tuple)):
                f = f[0]
            return f
        
        feats_list = [unwrap(f) for f in feats_list]
        n_feats = len(feats_list)
        f1, f2, f3 = feats_list[:3]
        f4 = feats_list[3] if n_feats > 3 else feats_list[2]
        
        del feats
        torch.cuda.empty_cache()
        
        # HOACM (sử dụng checkpoint để tiết kiệm VRAM)
        f1 = checkpoint(self.hoacm1, f1, use_reentrant=False)
        f2 = checkpoint(self.hoacm2, f2, use_reentrant=False)
        f3 = checkpoint(self.hoacm3, f3, use_reentrant=False)
        f4 = checkpoint(self.hoacm4, f4, use_reentrant=False)
        
        # Decoder - VSSBlock sử dụng Checkpoint
        x = self.up1(f4)
        f3 = F.interpolate(f3, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = x + f3
        x = checkpoint(self.vss1, x, use_reentrant=False)
        
        x = self.up2(x)
        f2 = F.interpolate(f2, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = x + f2
        x = checkpoint(self.vss2, x, use_reentrant=False)
        
        x = self.up3(x)
        f1 = F.interpolate(f1, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = x + f1
        x = checkpoint(self.vss3, x, use_reentrant=False)
        
        x = self.up4(x)
        x = checkpoint(self.vss4, x, use_reentrant=False)
        
        # Lớp phân loại cuối cùng
        x = self.final(x)
        
        # ĐẢM BẢO KÍCH THƯỚC ĐẦU RA (outputs) KHỚP VỚI KÍCH THƯỚC MẶT NẠ (masks)
        if x.shape[2] != target_h or x.shape[3] != target_w:
            x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
        return self.sigmoid(x)