import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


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
    def __init__(self, encoder_channels=(64, 128, 256, 512),
                 decode_channels=64, dropout=0.1, num_classes=6,
                 use_aux_loss=False):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        c = decode_channels
        self.use_aux_loss = use_aux_loss
        self.pre_conv = nn.Sequential(
            nn.Conv2d(c4, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.b4 = DoubleConv(c, c)
        self.p3 = UpConcat(c3, c)
        self.p2 = UpConcat(c2, c)
        self.p1 = UpConcat(c1, c)
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(c, c),
            nn.Dropout2d(p=dropout, inplace=True),
            nn.Conv2d(c, num_classes, 1, bias=False),
        )
        if use_aux_loss:
            self.aux_head = AuxHead(c, num_classes)

    def forward(self, res1, res2, res3, res4, h, w):
        d4 = self.b4(self.pre_conv(res4))
        d3 = self.p3(d4, res3)
        d2 = self.p2(d3, res2)
        d1 = self.p1(d2, res1)
        x = self.segmentation_head(d1)
        x = F.interpolate(x, size=(h, w), mode='bilinear',
                          align_corners=False)
        if self.training and self.use_aux_loss:
            # Match original UNetFormer auxiliary resize convention.
            h4 = F.interpolate(d4, size=d2.shape[-2:], mode='bilinear',
                               align_corners=True)
            h3 = F.interpolate(d3, size=d2.shape[-2:], mode='bilinear',
                               align_corners=True)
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

        self.decoder = Decoder(
            encoder_channels=self.backbone.feature_info.channels(),
            decode_channels=decode_channels, dropout=dropout,
            num_classes=num_classes, use_aux_loss=use_aux_loss,
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        return self.decoder(res1, res2, res3, res4, h, w)
