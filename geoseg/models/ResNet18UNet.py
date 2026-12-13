# ResNet18-UNet + GL-VSS + ECA: two-module ablation, no auxiliary head.
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange
from timm.models.layers import DropPath
from geoseg.models.umamba_v12.ssm import Mamba_Block
import torch.utils.checkpoint as checkpoint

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
        sum = x+y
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

        fusion = self.conv1(adaptive_fusion)
        out = self.conv2(sum)

        # 保留 FeatureEmbedding 内部残差
        return out + fusion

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
        # 当前由 ECA 负责解码阶段的上采样

        return x

class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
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
        if c <= 0 or c % 4 != 0:
            raise ValueError("decode_channels must be positive and divisible by 4 for GL-VSS.")

        # Keep original deepest-feature projection.
        self.pre_conv = nn.Sequential(
            nn.Conv2d(c4, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.b4 = GL_VSS(dim=c, depth=1, drop_path=0., d_state=16)

        # ECA performs upsampling, alignment and cross-feature fusion before GL-VSS.
        self.p3 = EfficientCrossFusion(
            in_channels=c3, decode_channels=c,
            num_heads=1, key_channels_ratio=4, use_gate=False,
        )
        self.b3 = GL_VSS(dim=c, depth=1, drop_path=0., d_state=16)
        self.p2 = EfficientCrossFusion(
            in_channels=c2, decode_channels=c,
            num_heads=1, key_channels_ratio=4, use_gate=False,
        )
        self.b2 = GL_VSS(dim=c, depth=1, drop_path=0., d_state=16)
        self.p1 = EfficientCrossFusion(
            in_channels=c1, decode_channels=c,
            num_heads=1, key_channels_ratio=4, use_gate=False,
        )
        self.b1 = GL_VSS(dim=c, depth=1, drop_path=0., d_state=16)

        # Original main segmentation head. No auxiliary head.
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(c, c),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.Conv2d(c, num_classes, 1, bias=False),
        )

    def forward(self, res1, res2, res3, res4, h, w):
        d4 = self.b4(self.pre_conv(res4))
        d3 = self.p3(d4, res3)
        d3 = self.b3(d3)
        d2 = self.p2(d3, res2)
        d2 = self.b2(d2)
        d1 = self.p1(d2, res1)
        d1 = self.b1(d1)
        x = self.segmentation_head(d1)
        x = F.interpolate(x, size=(h, w), mode='bilinear',
                          align_corners=False)
        return x

class ResNet18UNet(nn.Module):
    def __init__(self, decode_channels=64, dropout=0.1,
                 backbone_name='swsl_resnet18', pretrained=False,
                 num_classes=6, pretrained_path=None,
                 use_aux_loss=False):
        super().__init__()
        if use_aux_loss:
            raise ValueError("This GL-VSS + ECA ablation does not support auxiliary supervision.")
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
