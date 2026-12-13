# ResNet18-UNet + ECA: single-module ablation, no auxiliary head.
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            ConvBNReLU(in_channels, out_channels),
            ConvBNReLU(out_channels, out_channels),
        )

class LocalResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.body = nn.Sequential(
            # 3×3深度卷积：局部空间特征提取
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=channels,
                bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            # 1×1逐点卷积：通道信息交互
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels)
        )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))

class EfficientCrossFusion(nn.Module):
    def __init__(self,
                 in_channels=128,
                 decode_channels=64,
                 num_heads=1,
                 key_channels_ratio=4,
                 use_gate=False):
        super().__init__()

        if num_heads <= 0 or key_channels_ratio <= 0:
            raise ValueError(
                "num_heads and key_channels_ratio must be positive"
            )

        if decode_channels % key_channels_ratio != 0:
            raise ValueError(
                "decode_channels must be divisible by key_channels_ratio"
            )

        # Q、K的通道压缩比例，参考MSGCNet
        key_channels = decode_channels // key_channels_ratio

        if key_channels % num_heads != 0 or \
                decode_channels % num_heads != 0:
            raise ValueError(
                "Q/K and V channels must be divisible by num_heads"
            )

        self.num_heads = num_heads
        self.use_gate = use_gate

        # ==========================================
        # 1. 特征通道对齐与归一化
        # 保留原来的DGCA设计
        # ==========================================

        self.pre_conv = Conv(
            in_channels, decode_channels, kernel_size=1
        )

        self.norm_d = nn.BatchNorm2d(decode_channels)
        self.norm_e = nn.BatchNorm2d(decode_channels)

        # ==========================================
        # 2. Q、K、V投影
        # 参考MSGCNet EfficientCrossAttention
        # Q、K进行通道压缩，V保持原通道数
        # ==========================================

        # Decoder生成Query
        self.q = nn.Conv2d(
            decode_channels, key_channels,
            kernel_size=1, bias=False
        )

        # Encoder生成Key
        self.k = nn.Conv2d(
            decode_channels, key_channels,
            kernel_size=1, bias=False
        )

        # Encoder生成Value
        self.v = nn.Conv2d(
            decode_channels, decode_channels,
            kernel_size=1, bias=False
        )

        # ==========================================
        # 3. Gated Attention
        # 仅实验2使用
        # ==========================================

        if use_gate:
            self.gate_conv = nn.Conv2d(
                decode_channels, num_heads,
                kernel_size=1, bias=True
            )

            nn.init.zeros_(self.gate_conv.weight)
            nn.init.zeros_(self.gate_conv.bias)

        # ==========================================
        # 4. 注意力输出投影
        # ==========================================

        self.proj = nn.Conv2d(
            decode_channels, decode_channels,
            kernel_size=1, bias=False
        )

        # ==========================================
        # 5. 局部残差增强分支
        # ==========================================

        # 拼接后的跨层级特征融合与通道压缩
        self.merge = ConvBNReLU(
            2 * decode_channels,
            decode_channels,
            kernel_size=1
        )

        # 轻量化局部残差增强
        self.resblock = LocalResidualBlock(
            decode_channels
        )

    def forward(self, x, res):

        B, _, H, W = res.shape

        # ==========================================
        # Step 1. 特征对齐
        # ==========================================

        # Decoder空间尺寸与Encoder对齐
        D = F.interpolate(
            x,
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )

        # Encoder通道对齐
        E = self.pre_conv(res)

        # 分别进行BatchNorm
        Dn = self.norm_d(D)
        En = self.norm_e(E)

        # ==========================================
        # Step 2. 生成Q、K、V并拆分注意力头
        # ==========================================

        q = rearrange(
            self.q(Dn),
            'b (h d) y x -> b h d (y x)',
            h=self.num_heads
        )

        k = rearrange(
            self.k(En),
            'b (h d) y x -> b h d (y x)',
            h=self.num_heads
        )

        v = rearrange(
            self.v(En),
            'b (h d) y x -> b h d (y x)',
            h=self.num_heads
        )

        # ==========================================
        # Step 3. Efficient Cross Attention
        # 参考MSGCNet官方源码
        # ==========================================

        # Q沿特征通道维度进行Softmax
        q = F.softmax(q, dim=-2)

        # K沿空间Token维度进行Softmax
        k = F.softmax(k, dim=-1)

        # 首先计算K与V之间的全局上下文
        context = k @ v.transpose(-2, -1)

        # 再利用Query检索全局上下文信息
        out = context.transpose(-2, -1) @ q

        # ==========================================
        # Step 4. Gated Attention
        # 仅当use_gate=True时执行
        # ==========================================

        if self.use_gate:

            # Decoder生成逐位置、逐头门控分数
            g = self.gate_conv(Dn)

            # [B, heads, 1, H*W]
            g = g.flatten(2).unsqueeze(2)

            # Sigmoid门控
            out = out * torch.sigmoid(g).to(out.dtype)

        # ==========================================
        # Step 5. 全局注意力分支输出
        # ==========================================

        out = out.reshape(B, -1, H, W)

        out = self.proj(out)

        # ==========================================
        # Step 6. 局部残差增强分支
        # ==========================================

        # 编码器与解码器特征拼接
        local = torch.cat([D, E], dim=1)

        # 跨层级特征融合与通道压缩
        local = self.merge(local)

        # 局部空间特征增强
        local = self.resblock(local)

        # ==========================================
        # Step 7. 全局与局部特征融合
        # ==========================================

        return local + out

class Decoder(nn.Module):
    def __init__(self, encoder_channels=(64, 128, 256, 512),
                 decode_channels=64, dropout=0.1, num_classes=6):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        c = decode_channels

        # 保留原始 UNet 的深层通道压缩和双卷积
        self.pre_conv = nn.Sequential(
            nn.Conv2d(c4, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.b4 = DoubleConv(c, c)

        # ECA 整体替换三处 UpConcat，不额外叠加双卷积
        self.p3 = EfficientCrossFusion(
            in_channels=c3, decode_channels=c,
            num_heads=1, key_channels_ratio=4, use_gate=False,
        )
        self.p2 = EfficientCrossFusion(
            in_channels=c2, decode_channels=c,
            num_heads=1, key_channels_ratio=4, use_gate=False,
        )
        self.p1 = EfficientCrossFusion(
            in_channels=c1, decode_channels=c,
            num_heads=1, key_channels_ratio=4, use_gate=False,
        )

        # 保留原始分割预测头，无辅助头
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(c, c),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.Conv2d(c, num_classes, 1, bias=False),
        )

    def forward(self, res1, res2, res3, res4, h, w):
        d4 = self.b4(self.pre_conv(res4))
        d3 = self.p3(d4, res3)
        d2 = self.p2(d3, res2)
        d1 = self.p1(d2, res1)
        x = self.segmentation_head(d1)
        return F.interpolate(x, size=(h, w), mode='bilinear',
                             align_corners=False)


class ResNet18UNet(nn.Module):
    def __init__(self, decode_channels=64, dropout=0.1,
                 backbone_name='swsl_resnet18', pretrained=False,
                 num_classes=6, pretrained_path=None,
                 use_aux_loss=False):
        super().__init__()
        if use_aux_loss:
            raise ValueError("This ECA ablation does not support auxiliary supervision.")
        if pretrained_path is not None and not os.path.isfile(pretrained_path):
            raise FileNotFoundError(pretrained_path)
        self.backbone = timm.create_model(
            backbone_name, features_only=True, output_stride=32,
            out_indices=(1, 2, 3, 4),
            pretrained=pretrained and pretrained_path is None,
        )
        if pretrained_path is not None:
            state = torch.load(pretrained_path, map_location='cpu')
            # Accept bare state dictionaries and common checkpoint wrappers.
            for key in ('state_dict', 'model_state_dict', 'model'):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
            target = self.backbone.state_dict()
            matched = {}
            for key, value in state.items():
                if not torch.is_tensor(value):
                    continue
                while key.startswith(('module.', 'model.', 'backbone.')):
                    key = key.split('.', 1)[1]
                for candidate in (key, 'model.' + key):
                    if candidate in target and value.shape == target[candidate].shape:
                        matched[candidate] = value
                        break
            missing_params = set(dict(self.backbone.named_parameters())) - set(matched)
            if missing_params:
                raise RuntimeError('Incomplete pretrained backbone: '
                                   + ', '.join(sorted(missing_params)[:10]))
            result = self.backbone.load_state_dict(matched, strict=False)
            print(f'[ResNet18UNet] Loaded {len(matched)} backbone tensors from {pretrained_path}; '
                  f'missing buffers: {len(result.missing_keys)}')
        elif not pretrained:
            print('[ResNet18UNet] Training from scratch.')

        encoder_channels = self.backbone.feature_info.channels()
        self.decoder = Decoder(
            encoder_channels=encoder_channels,
            decode_channels=decode_channels, dropout=dropout,
            num_classes=num_classes,
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        return self.decoder(res1, res2, res3, res4, h, w)
