from collections import OrderedDict

from torch import nn


def _conv(in_channels, out_channels, padding_mode):
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode=padding_mode)


def _block(in_channels, out_channels, padding_mode):
    return nn.Sequential(OrderedDict(
        conv=_conv(in_channels, out_channels, padding_mode),
        norm=nn.GroupNorm(4, out_channels),
        activation=nn.GELU(),
    ))


class Encoder(nn.Module):
    def __init__(self, *, ch, ch_mult, in_channels, z_channels, padding_mode="zeros"):
        super().__init__()
        self.conv_in = _conv(in_channels, ch, padding_mode)
        self.down = nn.ModuleList()
        width = ch
        for level, multiplier in enumerate(ch_mult):
            next_width = ch * multiplier
            stage = nn.Sequential()
            stage.add_module("block", nn.Sequential(_block(width, next_width, padding_mode)))
            width = next_width
            if level < len(ch_mult) - 1:
                pad = nn.ZeroPad2d if padding_mode == "zeros" else nn.ReplicationPad2d
                stage.add_module("downsample", nn.Sequential(OrderedDict(
                    pad=pad((0, 1, 0, 1)),
                    conv=nn.Conv2d(width, width, 3, stride=2),
                )))
            self.down.append(stage)
        self.conv_out = _conv(width, z_channels, padding_mode)

    def forward(self, x):
        x = self.conv_in(x)
        for stage in self.down:
            x = stage(x)
        return self.conv_out(x)


class Decoder(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult, z_channels, padding_mode="zeros"):
        super().__init__()
        width = ch * ch_mult[-1]
        self.conv_in = _conv(z_channels, width, padding_mode)
        self.up = nn.ModuleList()
        for level in reversed(range(len(ch_mult))):
            next_width = ch * ch_mult[level]
            stage = nn.Sequential()
            stage.add_module("block", nn.Sequential(
                _block(width, next_width, padding_mode),
                _block(next_width, next_width, padding_mode),
            ))
            width = next_width
            if level > 0:
                stage.add_module("upsample", nn.Sequential(OrderedDict(
                    resize=nn.Upsample(scale_factor=2, mode="nearest"),
                    conv=_conv(width, width, padding_mode),
                )))
            self.up.insert(0, stage)
        self.conv_out = _conv(width, out_ch, padding_mode)

    def forward(self, x):
        x = self.conv_in(x)
        for stage in reversed(self.up):
            x = stage(x)
        return self.conv_out(x)
