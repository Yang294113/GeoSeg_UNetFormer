import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import DropPath
from geoseg.models.umamba_v12.ssm import Mamba_Block


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )

class SeparableConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBNReLU, self).__init__(
            #groups=in_channels，深度可分离卷积
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU6()
        )


class CoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(
            channels, hidden,
            kernel_size=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU()

        self.conv_h = nn.Conv2d(
            hidden, channels,
            kernel_size=1,
            bias=True
        )

        self.conv_w = nn.Conv2d(
            hidden, channels,
            kernel_size=1,
            bias=True
        )

    def forward(self, x):

        B, C, H, W = x.shape

        # 沿宽方向池化，保留高度位置信息
        x_h = x.mean(dim=3, keepdim=True)

        # 沿高方向池化，保留宽度位置信息
        x_w = x.mean(dim=2, keepdim=True)
        x_w = x_w.permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)

        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        y_h, y_w = torch.split(y, [H, W], dim=2)

        y_w = y_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))

        return x * a_h * a_w


class AMMBMambaBlock(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        drop_path=0.,
        d_state=16,
    ):
        super().__init__()

        self.self_attention = Mamba_Block(
            depth=1,
            embed_dim=hidden_dim,
            out_dim=hidden_dim,
            ssm_cfg={'d_state': d_state},
            bimamba_type='None'
        )

        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0.
            else nn.Identity()
        )

    def forward(self, x):
        return self.drop_path(self.self_attention(x))


class X4GuidedComplementaryMamba(nn.Module):
    def __init__(
        self,
        encoder_channels=(64, 128, 256, 512),
        out_channels=64,
        d_state=16,
    ):
        super().__init__()

        c1, c2, c3, c4 = encoder_channels
        d = out_channels

        # ==========================================
        # 1. Multi-scale projection
        # ==========================================

        self.proj1 = ConvBNReLU(c1, d, kernel_size=1)
        self.proj2 = ConvBNReLU(c2, d, kernel_size=1)
        self.proj3 = ConvBNReLU(c3, d, kernel_size=1)
        self.proj4 = ConvBNReLU(c4, d, kernel_size=1)

        # ==========================================
        # 2. Unified relation modeling
        # 7d -> d
        # ==========================================

        self.relation_reduce = ConvBNReLU(
            7 * d,
            d,
            kernel_size=1
        )

        # ==========================================
        # 3. Coordinate Attention
        # ==========================================

        self.ca = CoordinateAttention(
            d,
            reduction=16
        )

        # ==========================================
        # 4. Spatial gate generator
        # ==========================================

        self.gate = nn.Sequential(

            nn.Conv2d(
                d, d,
                kernel_size=3,
                padding=1,
                groups=d,
                bias=False
            ),

            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                d, 3,
                kernel_size=1,
                bias=True
            )
        )

        # ==========================================
        # 5. Complementary feature fusion
        # ==========================================

        self.fusion = nn.Sequential(

            ConvBNReLU(
                4 * d,
                d,
                kernel_size=1
            ),

            SeparableConvBNReLU(
                d,
                d,
                kernel_size=3
            )
        )

        # ==========================================
        # 6. Mamba global modeling
        # 固定启用AMMB专用Mamba
        # ==========================================

        self.mamba = AMMBMambaBlock(
            hidden_dim=d,
            drop_path=0.,
            d_state=d_state
        )

    def forward(self, res1, res2, res3, res4):

        target_size = res4.shape[-2:]

        # ==========================================
        # Step 1. 空间对齐 + 通道对齐
        # ==========================================

        z1 = F.interpolate(
            res1,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )
        z1 = self.proj1(z1)

        z2 = F.interpolate(
            res2,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )
        z2 = self.proj2(z2)

        z3 = F.interpolate(
            res3,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )
        z3 = self.proj3(z3)

        z4 = self.proj4(res4)

        # ==========================================
        # Step 2. X4-guided discrepancy modeling
        # ==========================================

        d1 = torch.abs(z1 - z4)
        d2 = torch.abs(z2 - z4)
        d3 = torch.abs(z3 - z4)

        # ==========================================
        # Step 3. Unified relation feature
        # ==========================================

        relation = torch.cat(
            [z1, z2, z3, z4, d1, d2, d3],
            dim=1
        )

        relation = self.relation_reduce(relation)

        # ==========================================
        # Step 4. Coordinate-aware enhancement
        # ==========================================

        relation = self.ca(relation)

        # ==========================================
        # Step 5. Generate spatial gates
        # ==========================================

        gate = self.gate(relation)
        gate = torch.sigmoid(gate)

        g1 = gate[:, 0:1, :, :]
        g2 = gate[:, 1:2, :, :]
        g3 = gate[:, 2:3, :, :]

        # ==========================================
        # Step 6. Complementary information selection
        # ==========================================

        c1 = g1 * z1
        c2 = g2 * z2
        c3 = g3 * z3

        # ==========================================
        # Step 7. Multi-scale fusion
        # ==========================================

        fusion = torch.cat(
            [z4, c1, c2, c3],
            dim=1
        )

        fusion = self.fusion(fusion)

        # ==========================================
        # Step 8. Mamba global modeling
        # ==========================================

        global_feature = self.mamba(fusion)

        # ==========================================
        # Step 9. X4 residual
        # ==========================================

        out = global_feature + z4

        return out




class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            ConvBNReLU(in_channels, out_channels),
            ConvBNReLU(out_channels, out_channels),
        )


class UpConcat(nn.Module):
    def __init__(self, skip_channels, decode_channels=64):
        super().__init__()
        self.conv = DoubleConv(skip_channels + decode_channels,
                               decode_channels)

    def forward(self, x, res):
        x = F.interpolate(x, size=res.shape[-2:], mode='bilinear',
                          align_corners=False)
        x = torch.cat([res, x], dim=1)
        return self.conv(x)


class AuxHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv = ConvBNReLU(in_channels, in_channels)
        self.drop = nn.Dropout(0.1)
        self.conv_out = nn.Conv2d(in_channels, num_classes, 1, bias=False)

    def forward(self, x, h, w):
        x = self.conv_out(self.drop(self.conv(x)))
        return F.interpolate(x, size=(h, w), mode='bilinear',
                             align_corners=False)



class Decoder(nn.Module):
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),
                 decode_channels=64,
                 dropout=0.1,
                 num_classes=6,
                 use_aux_loss=False):
        super().__init__()

        c1, c2, c3, c4 = encoder_channels
        c = decode_channels

        self.use_aux_loss = use_aux_loss

        # ==========================================
        # AMMB已经完成通道压缩，因此删除pre_conv
        # ==========================================

        # 保留原始UNet的双卷积模块
        self.b4 = DoubleConv(c, c)

        # 保留原始UNet的跳跃连接
        self.p3 = UpConcat(c3, c)
        self.p2 = UpConcat(c2, c)
        self.p1 = UpConcat(c1, c)

        # 保留原始分割预测头
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(c, c),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.Conv2d(c, num_classes, 1, bias=False),
        )

        # 保留原始辅助监督接口
        if use_aux_loss:
            self.aux_head = AuxHead(c, num_classes)

    def forward(self, res1, res2, res3, res4, h, w):

        # AMMB输出已经是64通道
        d4 = self.b4(res4)

        # 原始UNet逐级上采样与特征融合
        d3 = self.p3(d4, res3)
        d2 = self.p2(d3, res2)
        d1 = self.p1(d2, res1)

        # 主分割预测
        x = self.segmentation_head(d1)

        x = F.interpolate(
            x,
            size=(h, w),
            mode='bilinear',
            align_corners=False
        )

        # 原始辅助监督逻辑保持不变
        if self.training and self.use_aux_loss:

            h4 = F.interpolate(
                d4,
                size=d2.shape[-2:],
                mode='bilinear',
                align_corners=True
            )

            h3 = F.interpolate(
                d3,
                size=d2.shape[-2:],
                mode='bilinear',
                align_corners=True
            )

            ah = self.aux_head(h4 + h3 + d2, h, w)

            return x, ah

        return x



class ResNet18UNet(nn.Module):
    def __init__(self, decode_channels=64, dropout=0.1,
                 backbone_name='swsl_resnet18', pretrained=False,
                 num_classes=6, pretrained_path=None,
                 use_aux_loss=False):
        super().__init__()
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

        # ==========================================
        # AMMB：编码器末端多尺度互补特征增强
        # ==========================================

        self.x4_enhance = X4GuidedComplementaryMamba(
            encoder_channels=encoder_channels,
            out_channels=decode_channels,
            d_state=16,
        )

        # ==========================================
        # 原始UNet解码器
        # ==========================================

        self.decoder = Decoder(
            encoder_channels=encoder_channels,
            decode_channels=decode_channels,
            dropout=dropout,
            num_classes=num_classes,
            use_aux_loss=use_aux_loss,
        )

    def forward(self, x):

        # 记录原始输入尺寸
        h, w = x.shape[-2:]

        # ==========================================
        # 1. ResNet18编码器
        # ==========================================

        res1, res2, res3, res4 = self.backbone(x)

        # ==========================================
        # 2. AMMB深层特征增强
        # ==========================================

        res4 = self.x4_enhance(
            res1,
            res2,
            res3,
            res4
        )

        # ==========================================
        # 3. 原始UNet解码器
        # ==========================================

        x = self.decoder(
            res1,
            res2,
            res3,
            res4,
            h,
            w
        )

        return x
