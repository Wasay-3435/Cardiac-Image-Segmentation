
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two convolutional layers with ReLU activation."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBottleneck(nn.Module):
    """Transformer encoder operating on spatial feature tokens."""

    def __init__(
        self,
        channels=128,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        base_size=32,
    ):
        super().__init__()

        self.position_embedding = nn.Parameter(
            torch.zeros(1, channels, base_size, base_size)
        )

        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=num_heads,
            dim_feedforward=channels * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(channels),
        )

    def forward(self, x):
        batch, channels, height, width = x.shape

        position = self.position_embedding

        if position.shape[-2:] != (height, width):
            position = F.interpolate(
                position,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )

        x = x + position

        # Convert feature map to a sequence of spatial tokens.
        x = x.flatten(2).transpose(1, 2)

        x = self.transformer(x)

        # Convert tokens back to a feature map.
        x = x.transpose(1, 2).reshape(
            batch, channels, height, width
        )

        return x


class TransformerDecoderBlock(nn.Module):
    """Upsampling block with encoder skip connection."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )

        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels,
        )

    def forward(self, x, skip):
        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


class TransformerUNet(nn.Module):
    """
    Lightweight hybrid CNN-Transformer U-Net.

    The CNN encoder extracts local features.
    The Transformer bottleneck models global context.
    The CNN decoder reconstructs the segmentation map.
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        self.pool = nn.MaxPool2d(2, 2)

        # CNN encoder
        self.encoder1 = DoubleConv(in_channels, 16)
        self.encoder2 = DoubleConv(16, 32)
        self.encoder3 = DoubleConv(32, 64)
        self.encoder4 = DoubleConv(64, 128)

        # Downsampling before Transformer
        self.bottleneck_conv = DoubleConv(128, 128)

        # Transformer bottleneck
        self.transformer = TransformerBottleneck(
            channels=128,
            num_heads=4,
            num_layers=2,
            dropout=0.1,
            base_size=32,
        )

        # CNN decoder
        self.decoder1 = TransformerDecoderBlock(128, 128, 128)
        self.decoder2 = TransformerDecoderBlock(128, 64, 64)
        self.decoder3 = TransformerDecoderBlock(64, 32, 32)
        self.decoder4 = TransformerDecoderBlock(32, 16, 16)

        # Segmentation output
        self.final_conv = nn.Conv2d(
            16,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x):

        # Encoder
        x1 = self.encoder1(x)
        x2 = self.encoder2(self.pool(x1))
        x3 = self.encoder3(self.pool(x2))
        x4 = self.encoder4(self.pool(x3))

        # Bottleneck
        b = self.pool(x4)
        b = self.bottleneck_conv(b)
        b = self.transformer(b)

        # Decoder
        d = self.decoder1(b, x4)
        d = self.decoder2(d, x3)
        d = self.decoder3(d, x2)
        d = self.decoder4(d, x1)

        return self.final_conv(d)
