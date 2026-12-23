"""Optional foreground estimator for a single visible subject. Input and output are RGB and confidence."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _detector(device):
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_V2_Weights,
        maskrcnn_resnet50_fpn_v2,
    )

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    net = maskrcnn_resnet50_fpn_v2(
        weights=weights,
        min_size=576,
        max_size=1088,
        box_detections_per_img=5,
        box_score_thresh=0.35,
    )
    return net.eval().requires_grad_(False).to(device), weights.meta["categories"]


def masks(frames, category, device="cuda", batch_size=4):
    """Soft masks in [0,1]. Skip low-confidence or ambiguous frames."""
    import numpy as np
    import torch

    net, labels = _detector(device)
    idx = labels.index(category)
    masks = []
    with torch.inference_mode():
        for i in range(0, len(frames), batch_size):
            imgs = (
                torch.from_numpy(np.ascontiguousarray(frames[i : i + batch_size]))
                .to(device)
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            for pred in net(list(imgs)):
                valid = (pred["labels"] == idx) & (pred["scores"] > 0.65)
                if valid.sum().item() == 1:
                    m = pred["masks"][valid][0, 0].cpu().numpy()
                else:
                    m = np.zeros(frames.shape[1:3], np.float32)
                masks.append(m)
    return np.stack(masks)
