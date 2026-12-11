import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import timm
import os
import torch.utils.checkpoint as checkpoint


from geoseg.models.umamba_v12.ssm import Mamba_Block

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),#自动计算保持合理尺寸变化的 padding，当stride=1时，保持输出尺寸=输入尺寸的padding大小
            norm_layer(out_channels),
            nn.ReLU6()
        )


class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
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


class SeparableConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBN, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super(SeparableConv, self).__init__(
            #注意这里的卷积核如果是奇数，那么可以达到输入输出尺寸一致，如果是偶数，则需要对输入高宽尺寸+1才能达到一致
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class IdentityBlock(nn.Module):
    def __init__(self, in_channel, kernel_size, filters, rate=1):
        super(IdentityBlock, self).__init__()

        F1, F2, F3 = filters

        self.stage = nn.Sequential(
            nn.Conv2d(in_channel, F1, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F1),
            nn.ReLU(True),

            SeparableConvBNReLU(
                F1,
                F2,
                kernel_size,
                dilation=rate
            ),

            nn.Conv2d(F2, F3, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F3),
        )

        self.relu_1 = nn.ReLU(True)

    def forward(self, x):
        shortcut = x

        x = self.stage(x)
        x = x + shortcut
        x = self.relu_1(x)

        return x


class LocalFeature(nn.Module):
    def __init__(self, dim_in, dim_out):
        super(LocalFeature, self).__init__()

        # Diagnostic-only cache. It is populated only when explicitly enabled
        # during validation and never participates in backpropagation.
        self._capture_weights = False
        self._debug_scale_weights = None

        # ---------------------------------
        # 1. Basic local feature extraction
        # ---------------------------------
        self.branch1_1 = nn.Sequential(
            nn.Conv2d(
                dim_in,
                dim_out,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True
            ),
            nn.BatchNorm2d(dim_out),
            nn.SiLU()
        )

        self.branch1_2 = nn.Sequential(
            SeparableConvBNReLU(
                dim_in,
                dim_out,
                kernel_size=3
            )
        )

        # ---------------------------------
        # 2. Parallel multi-scale branches
        # ---------------------------------
        self.scale1 = IdentityBlock(
            in_channel=dim_out,
            kernel_size=3,
            filters=[dim_out, dim_out, dim_out],
            rate=1
        )

        self.scale2 = IdentityBlock(
            in_channel=dim_out,
            kernel_size=3,
            filters=[dim_out, dim_out, dim_out],
            rate=2
        )

        self.scale3 = IdentityBlock(
            in_channel=dim_out,
            kernel_size=3,
            filters=[dim_out, dim_out, dim_out],
            rate=3
        )

        # ---------------------------------
        # 3. Spatial scale weight generator
        # [B, 3C, H, W] -> [B, 3, H, W]
        # ---------------------------------
        self.scale_weight = nn.Conv2d(
            3 * dim_out,
            3,
            kernel_size=1,
            bias=True
        )

        # ---------------------------------
        # 4. Projection after adaptive fusion
        # ---------------------------------
        self.proj = SeparableConvBNReLU(
            dim_out,
            dim_out,
            kernel_size=3
        )

    def forward(self, x):

        # Basic local feature
        x_branch1_1 = self.branch1_1(x)
        x_branch1_2 = self.branch1_2(x)

        x_base = x_branch1_1 + x_branch1_2

        # ---------------------------------
        # Parallel multi-scale extraction
        # ---------------------------------
        l1 = self.scale1(x_base)   # dilation = 1
        l2 = self.scale2(x_base)   # dilation = 2
        l3 = self.scale3(x_base)   # dilation = 3

        # ---------------------------------
        # Generate spatial scale weights
        # ---------------------------------
        multi_scale = torch.cat(
            [l1, l2, l3],
            dim=1
        )

        # [B, 3, H, W]
        weight = self.scale_weight(multi_scale)

        # Softmax over scale dimension
        weight = F.softmax(weight, dim=1)

        if self._capture_weights:
            self._debug_scale_weights = weight.detach()

        # [B, 1, H, W]
        w1 = weight[:, 0:1, :, :]
        w2 = weight[:, 1:2, :, :]
        w3 = weight[:, 2:3, :, :]

        # ---------------------------------
        # Adaptive scale fusion
        # ---------------------------------
        out = (
            w1 * l1
            + w2 * l2
            + w3 * l3
        )

        out = self.proj(out)

        # Overall local-branch residual
        out = out + x_base

        return out

class FeatureEmbedding(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(FeatureEmbedding, self).__init__()

        # Diagnostic-only cache. See LocalFeature for details.
        self._capture_weights = False
        self._debug_fusion_weights = None
        self._debug_feature_norms = None

        # -------------------------------------------------
        # 原版保留：
        # Global + Local 的基础融合特征
        # -------------------------------------------------
        self.conv1 = SeparableConvBNReLU(
            in_channel,
            out_channel,
            kernel_size=3
        )

        # -------------------------------------------------
        # 新增：
        # Global-Local relation gate
        #
        # 输入:
        # [G, L, |G-L|, G*L]
        # channel = 4C
        #
        # 4C -> C/4 -> 2
        # 输出两个空间权重:
        # Global weight / Local weight
        # -------------------------------------------------
        hidden_channel = max(in_channel // 4, 1)

        self.gate = nn.Sequential(
            nn.Conv2d(
                4 * in_channel,
                hidden_channel,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                hidden_channel,
                2,
                kernel_size=1,
                bias=True
            )
        )

        # -------------------------------------------------
        # 原版保留：
        # 对自适应融合后的特征进一步提取
        # -------------------------------------------------
        self.conv2 = SeparableConvBNReLU(
            out_channel,
            out_channel,
            kernel_size=3
        )

    def forward(self, x, y):
        """
        x: global feature
        y: local feature

        shape:
        x, y -> [B, C, H, W]
        """

        # =================================================
        # 2. 构造 Global-Local 关系信息
        # ==========    =======================================

        # 差异信息：
        # 表示 Global 与 Local 在当前位置、当前通道上的差异
        diff = torch.abs(x - y)

        # 共同响应：
        # 两个分支同时出现较强响应时乘积也会较明显
        common = x * y

        # [B, 4C, H, W]
        relation = torch.cat(
            [x, y, diff, common],
            dim=1
        )

        # =================================================
        # 3. 生成 Global / Local 两张空间权重图
        # =================================================

        # [B, 2, H, W]
        weight = self.gate(relation)

        # 在 Global / Local 两个分支之间做 Softmax
        #
        # 对每一个空间位置:
        # wg + wl = 1
        weight = F.softmax(weight, dim=1)

        if self._capture_weights:
            self._debug_fusion_weights = weight.detach()

        # [B, 1, H, W]
        weight_global = weight[:, 0:1, :, :]
        weight_local = weight[:, 1:2, :, :]

        if self._capture_weights:
            with torch.no_grad():
                global_feature = x.detach()
                local_feature = y.detach()
                weighted_global = weight_global.detach() * global_feature
                weighted_local = weight_local.detach() * local_feature
                self._debug_feature_norms = {
                    'G': torch.norm(global_feature, p=2, dim=1, keepdim=True),
                    'L': torch.norm(local_feature, p=2, dim=1, keepdim=True),
                    'WgG': torch.norm(weighted_global, p=2, dim=1, keepdim=True),
                    'WlL': torch.norm(weighted_local, p=2, dim=1, keepdim=True),
                }

        # 先生成动态权重
        # weight_global, weight_local

        adaptive_fusion = (
                weight_global * x
                + weight_local * y
        )
        # 动态融合结果进入主要特征提取路径
        fusion = self.conv1(adaptive_fusion)
        out = self.conv2(fusion)

        # 保留 FeatureEmbedding 内部残差
        return out + fusion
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

class MambaBlock(nn.Module):
    def __init__(
        self,
        hidden_dim=0,
        drop_path=0.,
        d_state=16,
    ):
        super().__init__()

        self.self_attention = Mamba_Block(
            depth=1,
            embed_dim=hidden_dim // 4,
            out_dim=hidden_dim // 4,
            bimamba_type='None',
            ssm_cfg={"d_state": d_state}
        )

        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0.
            else nn.Identity()
        )

    def forward(self, x):

        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)

        x1 = self.drop_path(self.self_attention(x1))
        x2 = self.drop_path(self.self_attention(x2))
        x3 = self.drop_path(self.self_attention(x3))
        x4 = self.drop_path(self.self_attention(x4))

        x = torch.cat(
            [x1, x2, x3, x4],
            dim=1
        )

        return x

class GL_VSS(nn.Module):
    def __init__(
        self,
        dim=64,
        depth=1,
        drop_path=0.,
        d_state=16,
        use_checkpoint=False
    ):
        super(GL_VSS, self).__init__()

        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            MambaBlock(
                hidden_dim=dim,
                drop_path=drop_path,
                d_state=d_state
            )
            for _ in range(depth)
        ])

        # Local branch
        self.localfeature = LocalFeature(dim, dim)

        # Global-Local Feature Embedding
        self.featureembedding = FeatureEmbedding(dim, dim)

    def set_weight_capture(self, enabled):
        self.localfeature._capture_weights = bool(enabled)
        self.featureembedding._capture_weights = bool(enabled)
        if not enabled:
            self.localfeature._debug_scale_weights = None
            self.featureembedding._debug_fusion_weights = None
            self.featureembedding._debug_feature_norms = None

    def get_weight_cache(self):
        return {
            'fusion': self.featureembedding._debug_fusion_weights,
            'scales': self.localfeature._debug_scale_weights,
            'contributions': self.featureembedding._debug_feature_norms,
        }

    def forward(self, x):

        # -------------------------
        # Local branch
        # -------------------------
        local = self.localfeature(x)

        # -------------------------
        # Global branch
        # -------------------------
        globe = x

        for blk in self.blocks:
            if self.use_checkpoint:
                globe = checkpoint.checkpoint(blk, globe)
            else:
                globe = blk(globe)

        # -------------------------
        # Global + Local fusion
        # -------------------------
        x = self.featureembedding(globe, local) + globe

        # 注意：
        # UMFormer 原版这里会 ×2 上采样
        # 这里删除，因为 UNetFormer 的 WF / FRH 负责上采样

        return x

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
        # 4. 输出投影与后处理
        # ==========================================

        self.proj = nn.Conv2d(
            decode_channels, decode_channels,
            kernel_size=1, bias=False
        )

        self.post_conv = ConvBNReLU(
            decode_channels, decode_channels,
            kernel_size=3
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
        # Step 5. 合并多头与特征恢复
        # ==========================================

        # 合并多头与特征恢复
        out = out.reshape(B, -1, H, W)

        # 输出投影
        out = self.proj(out)

        # 同时保留Decoder和Encoder的直接传递路径
        out = self.post_conv(D + E + out)

        return out


class AuxHead(nn.Module):

    def __init__(self, in_channels=64, num_classes=8):
        super().__init__()
        self.conv = ConvBNReLU(in_channels, in_channels)
        self.drop = nn.Dropout(0.1)
        self.conv_out = Conv(in_channels, num_classes, kernel_size=1)

    def forward(self, x, h, w):
        #先对融合后的辅助特征进行一次特征加工
        feat = self.conv(x)
        #防止过拟合
        feat = self.drop(feat)
        #最后分类
        feat = self.conv_out(feat)
        #分类好的图进行上采样，恢复成原图尺寸
        feat = F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=False)
        return feat


class Decoder(nn.Module):
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),#encoder每一层输出特征图的通道数
                 decode_channels=64,#decoder每层保持64通道数
                 dropout=0.1,
                 window_size=8,
                 num_classes=6):
        super(Decoder, self).__init__()

        #b4,b3,b2都是自深向浅层attention，p3-p1都分别用作融合res3-res1
        self.b4 = GL_VSS(dim=decode_channels, depth=1, drop_path=0., d_state=16)
        self.b3 = GL_VSS(dim=decode_channels, depth=1, drop_path=0., d_state=16)
        self.p3 = EfficientCrossFusion(
            encoder_channels[-2],
            decode_channels,
            num_heads=1,
            key_channels_ratio=4
        )

        self.b2 = GL_VSS(dim=decode_channels, depth=1, drop_path=0., d_state=16)
        self.p2 = EfficientCrossFusion(
            encoder_channels[-3],
            decode_channels,
            num_heads=1,
            key_channels_ratio=4
        )
        # #训练时，初始化这些变量用于辅助头
        # if self.training:
        #     #分别用于4倍上采样和2倍上采样
        #     self.up4 = nn.UpsamplingBilinear2d(scale_factor=4)
        #     self.up3 = nn.UpsamplingBilinear2d(scale_factor=2)
        #     self.aux_head = AuxHead(decode_channels, num_classes)

        self.p1 = EfficientCrossFusion(
            encoder_channels[-4],
            decode_channels,
            num_heads=1,
            key_channels_ratio=4
        )
        self.b1 = GL_VSS(dim=decode_channels, depth=1, drop_path=0., d_state=16)

        self.segmentation_head = nn.Sequential(ConvBNReLU(decode_channels, decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               Conv(decode_channels, num_classes, kernel_size=1))
        self.init_weight()

    def forward(self, res1, res2, res3, res4, h, w):

        # 1/32：压缩通道并进行全局-局部特征建模
        x = self.b4(res4)

        # 1/32 → 1/16，与res3融合
        x = self.p3(x, res3)

        # 1/16：全局-局部特征建模
        x = self.b3(x)

        # 1/16 → 1/8，与res2融合
        x = self.p2(x, res2)

        # 1/8：全局-局部特征建模
        x = self.b2(x)

        # 1/8 → 1/4，与res1融合
        x = self.p1(x, res1)

        # 1/4：全局-局部特征建模
        x = self.b1(x)


        x = self.segmentation_head(x)

        # 恢复至原图尺寸
        x = F.interpolate(
            x,
            size=(h, w),
            mode='bilinear',
            align_corners=False
        )

        # 只返回主预测结果
        return x
    #权重初始化，实际上当前什么也没做
    def init_weight(self):
        #self.children()会遍历当前类所有第一层的子模块
        for m in self.children():
            #对当前所有子模块中的nn.Conv2d进行权重初始化
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class UNetFormer(nn.Module):
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',#指定使用骨干网络的名字
                 pretrained=True,
                 window_size=8,
                 num_classes=6,
                 pretrained_path=None#这里是为了本地加载resnet18的预训练权重自己加的
                 ):
        super().__init__()
        #初始化backbone，features_only=True表示只要中间特征，output_stride=32表示最终的feature相对于输入缩小32倍,out_indices=(1, 2, 3, 4)决定返回哪些层
        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 2, 3, 4), pretrained=False)
        
        # Load local pretrained weights from file if provided
        if pretrained_path is not None and os.path.exists(pretrained_path):
            state_dict = torch.load(pretrained_path, map_location='cpu')
            # FeatureListNet wraps the actual backbone in .model; try both
            try:
                self.backbone.model.load_state_dict(state_dict, strict=False)
                print(f'[UNetFormer] Loaded pretrained backbone from: {pretrained_path}')
            except Exception:
                try:
                    self.backbone.load_state_dict(state_dict, strict=False)
                    print(f'[UNetFormer] Loaded pretrained backbone from: {pretrained_path}')
                except Exception as e:
                    print(f'[UNetFormer] Warning: could not load pretrained weights: {e}')
        elif pretrained:
            # Original behavior: let timm download weights
            self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                              out_indices=(1, 2, 3, 4), pretrained=True)
        else:
            print('[UNetFormer] No pretrained weights loaded, training from scratch.')

        encoder_channels = self.backbone.feature_info.channels()

        # ==========================================
        # AMMB：编码器末端多尺度互补特征增强
        # ==========================================

        self.x4_enhance = X4GuidedComplementaryMamba(
            encoder_channels=encoder_channels,
            out_channels=decode_channels,
            d_state=16
        )

        # ==========================================
        # Decoder：GLvss + ECA
        # ==========================================

        self.decoder = Decoder(
            encoder_channels,
            decode_channels,
            dropout,
            window_size,
            num_classes
        )

    def set_gate_weight_capture(self, enabled):
        """Enable/disable diagnostic caching for all decoder GL-VSS stages."""
        for stage in ('b4', 'b3', 'b2'):
            getattr(self.decoder, stage).set_weight_capture(enabled)

    def get_gate_weight_cache(self):
        return {
            stage: getattr(self.decoder, stage).get_weight_cache()
            for stage in ('b4', 'b3', 'b2')
        }

    def forward(self, x):

        # 记录原始输入尺寸
        h, w = x.size()[-2:]

        # ==========================================
        # 1. ResNet18 Encoder
        # ==========================================

        res1, res2, res3, res4 = self.backbone(x)

        # ==========================================
        # 2. AMMB
        # 对X4进行多尺度互补增强
        # ==========================================

        res4 = self.x4_enhance(
            res1,
            res2,
            res3,
            res4
        )

        # ==========================================
        # 3. Decoder：GLvss + ECA
        # ==========================================

        # 解码器只返回主预测结果
        x = self.decoder(res1, res2, res3, res4, h, w)

        return x