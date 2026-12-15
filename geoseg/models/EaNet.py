"""EaNet, adapted from EaNet-master/models/EaNet.py (LKPP and multilevel decoder)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comparison_backbone import load_resnet


class ActivatedBatchNorm(nn.BatchNorm2d):
    """EaNet's ABN activation without the legacy InPlaceABNSync CUDA extension."""

    def forward(self, x):
        return F.leaky_relu(super().forward(x), negative_slope=0.01)


class Bottleneck(nn.Module):
    # EaNet-master/models/resnet.py uses activated BN only on the first two convs.
    def __init__(self, in_chan, out_chan, stride=1, dilation=1):
        super().__init__()
        mid = out_chan // 4
        self.conv1 = nn.Conv2d(in_chan, mid, 1, bias=False)
        self.bn1 = ActivatedBatchNorm(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = ActivatedBatchNorm(mid)
        self.conv3 = nn.Conv2d(mid, out_chan, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_chan)
        self.downsample = None
        if in_chan != out_chan or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_chan, out_chan, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_chan),
            )

    def forward(self, x):
        shortcut = x if self.downsample is None else self.downsample(x)
        x = self.bn1(self.conv1(x))
        x = self.bn2(self.conv2(x))
        return F.relu(self.bn3(self.conv3(x)) + shortcut, inplace=True)


def _stage(in_chan, out_chan, count, stride=1, dilation=1):
    return nn.Sequential(
        Bottleneck(in_chan, out_chan, stride, dilation),
        *(Bottleneck(out_chan, out_chan, dilation=dilation) for _ in range(count - 1)),
    )


class EaResNet(nn.Module):
    """Original output stride 16, with dilation 2 throughout the last stage."""

    def __init__(self, depth):
        super().__init__()
        blocks = {50: 6, 101: 23}[depth]
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = ActivatedBatchNorm(64)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = _stage(64, 256, 3)
        self.layer2 = _stage(256, 512, 4, stride=2)
        self.layer3 = _stage(512, 1024, blocks, stride=2)
        self.layer4 = _stage(1024, 2048, 3, dilation=2)

    def forward(self, x):
        x = self.maxpool(self.bn1(self.conv1(x)))
        feat4 = self.layer1(x)
        feat8 = self.layer2(feat4)
        feat16 = self.layer3(feat8)
        return feat4, feat8, feat16, self.layer4(feat16)


class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, dilation=1, *args, **kwargs):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_chan,
                out_chan,
                kernel_size = ks,
                stride = stride,
                padding = padding,
                dilation = dilation,
                bias = True)
        self.bn = ActivatedBatchNorm(out_chan)
        self.relu = nn.ReLU(inplace=False)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

class HADCLayer(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, dilation=1, mode='parallel', *args, **kwargs):
        super(HADCLayer, self).__init__()
        self.mode = mode
        self.ks = ks
        if ks > 3:
            padding = int(dilation*((ks-1)//2))
            if mode == 'cascade':
                self.hadc_layer = nn.Sequential(ConvBNReLU(in_chan, out_chan,
                                                  ks=[3, ks], dilation=[1, dilation],
                                                  padding=[1, padding]),
                                       ConvBNReLU(out_chan, out_chan,
                                                  ks=[ks, 3], dilation=[dilation, 1],
                                                  padding=[padding, 1]))
            elif mode == 'parallel':
                self.hadc_layer1 = ConvBNReLU(in_chan, out_chan,
                                              ks=[3, ks], dilation=[1, dilation],
                                              padding=[1, padding])
                self.hadc_layer2 = ConvBNReLU(in_chan, out_chan,
                                              ks=[ks, 3], dilation=[dilation, 1],
                                              padding=[padding, 1])
            else:
                raise Exception('No %s mode, please choose from cascade and parallel' % mode)

        elif ks ==3 :
            self.hadc_layer = ConvBNReLU(in_chan, out_chan, ks=ks, dilation=dilation, padding=dilation)

        else:
            self.hadc_layer = ConvBNReLU(in_chan, out_chan, ks=ks, dilation=1, padding=0)

        self.init_weight()

    def forward(self, x):
        if self.mode == 'cascade' or self.ks <= 3:
            return self.hadc_layer(x)
        elif self.mode == 'parallel' and self.ks > 3:
            x1 = self.hadc_layer1(x)
            x2 = self.hadc_layer2(x)
            return x1 + x2


    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class LKPBlock(nn.Module):
    def __init__(self, in_chan, out_chan, ks, dilation=[1, 2, 3], mode='parallel', *args, **kwargs):
        super(LKPBlock, self).__init__()
        if ks >= 3:
            self.lkpblock = nn.Sequential(HADCLayer(in_chan, out_chan,
                                                    ks=ks, dilation=dilation[0], mode=mode),
                                  HADCLayer(out_chan, out_chan,
                                            ks=ks, dilation=dilation[1], mode=mode),
                                  HADCLayer(out_chan, out_chan,
                                          ks=ks, dilation=dilation[2], mode=mode))
        else:
            self.lkpblock = HADCLayer(in_chan, out_chan, ks=ks)

        self.init_weight()

    def forward(self, x):
        return self.lkpblock(x)

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

class LKPP(nn.Module):
    def __init__(self, in_chan=2048, out_chan=256, ks_list=[7, 5, 3, 1], mode='parallel', with_gp=True, *args, **kwargs):
        super(LKPP, self).__init__()
        self.with_gp = with_gp
        self.conv1 = LKPBlock(in_chan, out_chan, ks=ks_list[0], dilation=[1, 2, 3], mode=mode)
        self.conv2 = LKPBlock(in_chan, out_chan, ks=ks_list[1], dilation=[1, 2, 3], mode=mode)
        self.conv3 = LKPBlock(in_chan, out_chan, ks=ks_list[2], dilation=[1, 2, 3], mode=mode)
        self.conv4 = LKPBlock(in_chan, out_chan, ks=ks_list[3], mode=mode)
        if self.with_gp:
            self.avg = nn.AdaptiveAvgPool2d((1, 1))
            self.conv1x1 = ConvBNReLU(in_chan, out_chan, ks=1)
            self.conv_out = ConvBNReLU(out_chan*5, out_chan, ks=1)
        else:
            self.conv_out = ConvBNReLU(out_chan*4, out_chan, ks=1)

        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        if self.with_gp:
            avg = self.avg(x)
            feat5 = self.conv1x1(avg)
            feat5 = F.interpolate(feat5, (H, W), mode='bilinear', align_corners=True)
            feat = torch.cat([feat1, feat2, feat3, feat4, feat5], 1)

        else:
            feat = torch.cat([feat1, feat2, feat3, feat4], 1)

        feat = self.conv_out(feat)
        return feat

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class Decoder(nn.Module):
    def __init__(self, n_classes, low_chan=(1024, 512, 256), *args, **kwargs):
        super(Decoder, self).__init__()
        self.conv_16 = ConvBNReLU(low_chan[0], 256, ks=3, padding=1)
        self.conv_8 = ConvBNReLU(low_chan[1], 128, ks=3, padding=1)
        self.conv_4 = ConvBNReLU(low_chan[2], 64, ks=3, padding=1)
        self.conv_fuse1 = ConvBNReLU(256, 128, ks=3, padding=1)
        self.conv_fuse2 = ConvBNReLU(128, 64, ks=3, padding=1)
        self.conv_fuse3 = ConvBNReLU(64, 64, ks=3, padding=1)


        self.fuse = ConvBNReLU(64, 64, ks=3, padding=1)

        self.conv_out = nn.Conv2d(64, n_classes, kernel_size=1, bias=False)

        self.init_weight()

    def forward(self, feat4, feat8, feat16, feat_lkpp):
        H, W = feat16.size()[2:]
        feat16_low = self.conv_16(feat16)
        feat8_low = self.conv_8(feat8)
        feat4_low = self.conv_4(feat4)
        feat_lkpp_up = F.interpolate(feat_lkpp, (H, W), mode='bilinear',
                align_corners=True)

        feat_out = self.conv_fuse1(feat16_low+feat_lkpp_up)
        H, W = feat8_low.size()[2:]
        feat_out = F.interpolate(feat_out, (H, W), mode='bilinear',
                align_corners=True)
        feat_out = self.conv_fuse2(feat_out+feat8_low)
        H, W = feat4_low.size()[2:]
        feat_out = F.interpolate(feat_out, (H, W), mode='bilinear',
                align_corners=True)
        feat_out = self.conv_fuse3(feat_out+feat4_low)

        logits = self.conv_out(self.fuse(feat_out))
        return logits

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class EaNet(nn.Module):
    def __init__(self, num_classes=6, backbone_depth=101):
        super().__init__()
        self.backbone_depth = backbone_depth
        self.backbone = load_resnet(EaResNet(backbone_depth), backbone_depth)
        self.lkpp = LKPP(in_chan=2048, out_chan=256, mode="parallel", with_gp=True)
        self.decoder = Decoder(num_classes)

    def forward(self, x):
        feat4, feat8, feat16, deep = self.backbone(x)
        logits = self.decoder(feat4, feat8, feat16, self.lkpp(deep))
        return F.interpolate(logits, x.shape[-2:], mode="bilinear", align_corners=True)
