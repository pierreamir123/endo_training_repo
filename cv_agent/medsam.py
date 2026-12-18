"""Optional local MedSAM box-prompt inference for outline review."""
import os
import threading

import numpy as np

_lock = threading.Lock()
_model = None
DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(__file__), "models", "medsam_vit_b.pth")


def available():
    return os.path.isfile(os.environ.get("MEDSAM_CHECKPOINT", DEFAULT_CHECKPOINT))


def predict(gray, box):
    """Return a binary image-sized proposal using the official MedSAM preprocessing."""
    global _model
    import torch
    import torch.nn.functional as functional
    from segment_anything import sam_model_registry
    from skimage.transform import resize

    with _lock:
        if _model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = sam_model_registry["vit_b"](checkpoint=os.environ.get("MEDSAM_CHECKPOINT", DEFAULT_CHECKPOINT)).to(device).eval()
        device = next(_model.parameters()).device
        height, width = gray.shape
        image = resize(gray, (1024, 1024), order=3, preserve_range=True,
                       anti_aliasing=True).astype(np.uint8).astype(np.float32)
        image = (image - image.min()) / max(float(image.max() - image.min()), 1e-8)
        image = np.repeat(image[None, None], 3, axis=1)
        x0, y0, x1, y1 = box
        prompt = torch.tensor([[[x0 * 1024 / width, y0 * 1024 / height,
                                 x1 * 1024 / width, y1 * 1024 / height]]], device=device)
        with torch.inference_mode():
            embedding = _model.image_encoder(torch.from_numpy(image).to(device))
            sparse, dense = _model.prompt_encoder(points=None, boxes=prompt, masks=None)
            masks, _ = _model.mask_decoder(image_embeddings=embedding,
                image_pe=_model.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, multimask_output=False)
            masks = functional.interpolate(torch.sigmoid(masks), size=(height, width),
                                           mode="bilinear", align_corners=False)
        return masks[0, 0].cpu().numpy() > 0.5
