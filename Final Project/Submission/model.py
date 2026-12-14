import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class LaneNetLike(nn.Module):
    """
    LaneNet-style network:
      - Encoder: ResNet-18 backbone
      - Decoder: upsampling to 1-channel lane mask
      - Curvature head: 2-class (0=straight, 1=curve)
    """

    def __init__(self, num_seg_channels: int = 1, num_curve_classes: int = 2,
                 pretrained: bool = True):
        super().__init__()

        # ---- Encoder (ResNet-18 without avgpool + fc) ----
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)

        self.encoder = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool,  # 1/4

            self.backbone.layer1,   # 1/4
            self.backbone.layer2,   # 1/8
            self.backbone.layer3,   # 1/16
            self.backbone.layer4,   # 1/32
        )
        enc_channels = 512  # last ResNet-18 feature depth

        # ---- Decoder for segmentation (upsample back to input size) ----
        self.up1 = nn.ConvTranspose2d(enc_channels, 256, kernel_size=2, stride=2)  # 1/16
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)           # 1/8
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)            # 1/4
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)             # 1/2
        self.up5 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)             # 1/1

        self.dec_conv1 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.dec_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.dec_conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.dec_conv4 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.dec_conv5 = nn.Conv2d(16, 16, kernel_size=3, padding=1)

        self.seg_head = nn.Conv2d(16, num_seg_channels, kernel_size=1)

        # ---- Curvature classification head (2 classes) ----
        self.curv_fc1 = nn.Linear(enc_channels, 128)
        self.curv_fc2 = nn.Linear(128, num_curve_classes)
        self.curv_dropout = nn.Dropout(0.5)

    def forward(self, x):
        # x: [B,3,H,W]
        feat = self.encoder(x)                  # [B,512,H/32,W/32]

        # ---- segmentation decoder ----
        d = F.relu(self.dec_conv1(self.up1(feat)))   # [B,256,H/16,W/16]
        d = F.relu(self.dec_conv2(self.up2(d)))      # [B,128,H/8,W/8]
        d = F.relu(self.dec_conv3(self.up3(d)))      # [B,64,H/4,W/4]
        d = F.relu(self.dec_conv4(self.up4(d)))      # [B,32,H/2,W/2]
        d = F.relu(self.dec_conv5(self.up5(d)))      # [B,16,H,W]
        seg_logits = self.seg_head(d)                # [B,1,H,W]

        # ---- curvature head ----
        gap = F.adaptive_avg_pool2d(feat, 1).view(feat.size(0), -1)  # [B,512]
        c = F.relu(self.curv_fc1(gap))
        c = self.curv_dropout(c)
        curve_logits = self.curv_fc2(c)              # [B,2]

        return seg_logits, curve_logits
