"""Grad-CAM: which parts of the photo made the network choose a class.

The idea (Selvaraju et al., 2017):
1. run the photo forward and keep the output of the last convolution block: 256 small maps (8 x 8);
2. take the score of the chosen class and compute its gradient with respect to those maps:
   how much the score would rise if each position of each map were a bit larger;
3. the average gradient of each map is that map's importance (one weight per map);
4. add up the maps times their weights, keep only the positive part (ReLU), and scale to 0-1.

The result is an 8 x 8 heatmap, made bigger to 32 x 32 and laid over the photo.
"""

import torch
import torch.nn.functional as F


def gradcam(model, layer, images, classes=None):
    """Heatmaps of shape (N, H, W) with values 0 to 1, and the classes they explain.

    images: a normalised batch (N, 3, H, W). classes: the class to explain for each image;
    by default the class the model predicts.
    """
    saved = {}
    # hooks: small functions PyTorch calls while running the layer forward and backward
    forward_hook = layer.register_forward_hook(lambda module, inputs, output: saved.update(maps=output))
    backward_hook = layer.register_full_backward_hook(
        lambda module, grad_in, grad_out: saved.update(grads=grad_out[0])
    )
    model.eval()
    try:
        # gradients are needed here, even though we are not training
        with torch.enable_grad():
            scores = model(images)
            if classes is None:
                classes = scores.argmax(dim=1)
            # the score of the chosen class for each image, summed so one backward pass does all
            model.zero_grad()
            scores.gather(1, classes.view(-1, 1)).sum().backward()
    finally:
        # always remove the hooks, or they stay on the model
        forward_hook.remove()
        backward_hook.remove()
    # one weight per map: the average of its gradient over all positions
    weights = saved["grads"].mean(dim=(2, 3), keepdim=True)
    # weighted sum of the maps, positive part only
    cam = F.relu((weights * saved["maps"]).sum(dim=1, keepdim=True))
    # from 8 x 8 up to the photo's size, smoothly
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    # scale each heatmap to 0-1; the small number avoids dividing by 0 for an all-zero map
    low = cam.amin(dim=(1, 2), keepdim=True)
    high = cam.amax(dim=(1, 2), keepdim=True)
    return ((cam - low) / (high - low + 1e-8)).detach(), classes
