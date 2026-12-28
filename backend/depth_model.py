from transformers import pipeline
from PIL import Image
import torch
import numpy as np
import io
import os

# Classes whose pixels are real ground and should not carry building height.
# Values follow vectorizer.CLASS_MAP (GAMUS class id * 30):
#   0 = others, 30 = ground, 60 = low vegetation, 120 = water, 150 = road (all flattened)
# Note: 90 is building and 180 is tree - those must NOT be flattened.
FLAT_CLASS_VALUES = (0, 30, 60, 120, 150)


AETHER_HEIGHT_WEIGHTS = os.path.join(os.path.dirname(__file__), "aether_height_dav2s.pt")
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


class DepthEstimator:
    def __init__(self):
        # Aerial-finetuned height model (model height units; metres not verified).
        self.metric = os.path.exists(AETHER_HEIGHT_WEIGHTS) and not os.environ.get("AETHER_DEPTH_MODEL")
        self.unit_status = (
            "model height units; metres not verified" if self.metric else "relative, unitless"
        )
        if self.metric:
            from transformers import AutoModelForDepthEstimation
            self.model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
            sd = torch.load(AETHER_HEIGHT_WEIGHTS, map_location="cpu")
            self.model.load_state_dict({k: v.float() for k, v in sd.items()})
            self.model.eval()
            print("Loaded aerial-finetuned height model (model units; metres not verified)")
            return
        # Use GPU if available
        self.device = 0 if torch.cuda.is_available() else -1
        # Default keeps the original v1 base model. Override with e.g.
        # AETHER_DEPTH_MODEL=depth-anything/Depth-Anything-V2-Base-hf or a
        # locally fine-tuned aerial checkpoint.
        model_id = os.environ.get("AETHER_DEPTH_MODEL", "LiheYoung/depth-anything-base-hf")
        print(f"Loading model {model_id} on device: {'GPU' if self.device == 0 else 'CPU'}")
        self.pipe = pipeline(task="depth-estimation", model=model_id, device=self.device)
        print("Model loaded.")

    def estimate_depth(self, image: Image.Image) -> bytes:
        """
        Takes a PIL Image, estimates depth, and returns a PNG grayscale image byte array.
        """
        max_size = 1024
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        self.last_float = None
        if self.metric:
            return self._estimate_metric(image)

        # Run inference
        result = self.pipe(image)
        depth_img = result["depth"]

        img_byte_arr = io.BytesIO()
        depth_img.save(img_byte_arr, format='PNG')
        return img_byte_arr.getvalue()

    def _estimate_metric(self, image: Image.Image) -> bytes:
        rgb = np.array(image.convert("RGB"), dtype=np.float64) / 255.0
        h, w = rgb.shape[:2]
        x = torch.tensor(((rgb - _MEAN) / _STD).transpose(2, 0, 1), dtype=torch.float32)[None]
        x = torch.nn.functional.interpolate(x, size=(504, 504), mode="bilinear")
        with torch.no_grad():
            out = self.model(pixel_values=x).predicted_depth
        out = torch.nn.functional.interpolate(out[:, None] if out.ndim == 3 else out, size=(h, w), mode="bilinear")[0, 0]
        # Keep the unquantised float32 model height units (metres not verified) for measurement/export; the uint8 PNG is display/legacy encoding only.
        self.last_float = np.clip(out.numpy().astype(np.float32), 0, None)
        arr = np.clip(np.rint(out.numpy()), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()

    def apply_semantic_flattening(self, depth_bytes: bytes, class_image: Image.Image) -> bytes:
        """
        Flattens the depth map in regions classified as ground/roads/water/vegetation.
        Building (90) and tree (180) pixels keep their estimated height.
        """
        depth_img = Image.open(io.BytesIO(depth_bytes)).convert("L")

        # Ensure sizes match
        if depth_img.size != class_image.size:
            class_image = class_image.resize(depth_img.size, Image.Resampling.NEAREST)

        depth_arr = np.array(depth_img, dtype=np.float32)
        class_arr = np.array(class_image.convert("L"))

        mask = np.isin(class_arr, FLAT_CLASS_VALUES)
        if not mask.any():
            return depth_bytes

        # Baseline = median depth over flat-ground pixels. More robust than the
        # global minimum, which can sit in a shadow or at the image border.
        baseline = float(np.median(depth_arr[mask]))

        depth_arr[mask] = baseline
        depth_arr = np.clip(depth_arr, 0, 255).astype(np.uint8)

        out_img = Image.fromarray(depth_arr)
        img_byte_arr = io.BytesIO()
        out_img.save(img_byte_arr, format='PNG')
        return img_byte_arr.getvalue()

# Singleton instance
depth_estimator = None

def get_estimator():
    global depth_estimator
    if depth_estimator is None:
        depth_estimator = DepthEstimator()
    return depth_estimator
