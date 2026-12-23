"""A small convolutional network (CNN) for 32 x 32 colour photos.

Three stages, each made of two convolution blocks and a max pooling:

    photo 3 x 32 x 32
    stage 1:  64 channels at 32 x 32  -> pool -> 16 x 16
    stage 2: 128 channels at 16 x 16  -> pool ->  8 x 8
    stage 3: 256 channels at  8 x 8   -> pool ->  4 x 4
    average over the 4 x 4 positions -> 256 numbers -> dropout -> 10 class scores

Each block is: convolution -> batch norm -> ReLU.
"""

from torch import nn


def block(channels_in, channels_out, kernel=3):
    """Convolution, then batch norm, then ReLU."""
    return nn.Sequential(
        # slides small filters over the picture; padding keeps the height and width the same.
        # no bias: the batch norm right after it has its own shift, so a bias would be wasted
        nn.Conv2d(channels_in, channels_out, kernel, padding=kernel // 2, bias=False),
        # rescales each channel to mean 0 and spread 1 over the batch, then learns a scale and shift:
        # makes training much faster and less sensitive to the learning rate
        nn.BatchNorm2d(channels_out),
        # keeps positive values and sets negatives to 0: the non-linearity
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    def __init__(self, classes=10, width=64, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            # the first filters are 5 x 5 instead of 3 x 3: they see a bit more, and are easier to look at
            block(3, width, kernel=5),
            block(width, width),
            # keep the largest value of each 2 x 2 square: halves height and width
            nn.MaxPool2d(2),
            block(width, width * 2),
            block(width * 2, width * 2),
            nn.MaxPool2d(2),
            block(width * 2, width * 4),
            # the last block: Grad-CAM looks at its output (8 x 8 positions)
            block(width * 4, width * 4),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            # the average of each channel over all positions: 256 numbers, wherever the object is
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            # randomly switch off 30% of the numbers during training, so the model can't rely on a few
            nn.Dropout(dropout),
            # one score per class
            nn.Linear(width * 4, classes),
        )

    def forward(self, x):
        return self.head(self.features(x))

    def last_conv_block(self):
        """The layer Grad-CAM uses: the last convolution block, before the final pooling."""
        return self.features[7]


def count_parameters(model):
    """How many numbers the model learns."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
