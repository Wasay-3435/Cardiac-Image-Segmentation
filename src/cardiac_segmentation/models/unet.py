import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Encoder(nn.Module):

    def __init__(self, in_channels=1):

        super().__init__()

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.conv1 = DoubleConv(in_channels, 64)
        self.conv2 = DoubleConv(64, 128)
        self.conv3 = DoubleConv(128, 256)
        self.conv4 = DoubleConv(256, 512)

    def forward(self, x):

        x1 = self.conv1(x)
        x2 = self.conv2(self.pool(x1))
        x3 = self.conv3(self.pool(x2))
        x4 = self.conv4(self.pool(x3))

        return x1, x2, x3, x4
    
class Bottleneck(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(512, 1024)

    def forward(self, x):

        x = self.pool(x)
        x = self.conv(x)

        return x
    
class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = self.up(x)

        # Combine decoder features with encoder features
        x = torch.cat([skip, x], dim=1)

        x = self.conv(x)

        return x
    
class Decoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.decoder1 = DecoderBlock(1024, 512, 512)
        self.decoder2 = DecoderBlock(512, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder4 = DecoderBlock(128, 64, 64)

    def forward(self, x, x1, x2, x3, x4):

        x = self.decoder1(x, x4)
        x = self.decoder2(x, x3)
        x = self.decoder3(x, x2)
        x = self.decoder4(x, x1)

        return x
    
class FinalConv(nn.Module):

    def __init__(self, in_channels=64, out_channels=1):

        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        return self.conv(x)
    
class UNet(nn.Module):

    def __init__(self, in_channels=1, out_channels=1):

        super().__init__()

        self.encoder = Encoder(in_channels)
        self.bottleneck = Bottleneck()
        self.decoder = Decoder()
        self.final_conv = FinalConv(
            in_channels=64,
            out_channels=out_channels
        )

    def forward(self, x):

        # Encoder
        x1, x2, x3, x4 = self.encoder(x)

        # Bottleneck
        b = self.bottleneck(x4)

        # Decoder
        d = self.decoder(b, x1, x2, x3, x4)

        # Final segmentation output
        output = self.final_conv(d)

        return output