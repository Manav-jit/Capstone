from transformers import pipeline
from PIL import Image
import torch
import numpy as np
import io
import os

_HERE = os.path.dirname(__file__)
# Default: GAMUS in-domain fine-tune (DC+NYC+PHL) when present. Set AETHER_SEG_WEIGHTS=aether_seg_b0.pt (or a path) to use the earlier DC-only v4 weights.
AETHER_WEIGHTS = os.path.join(_HERE, os.environ.get("AETHER_SEG_WEIGHTS") or (
    "aether_seg_b0_gamus.pt" if os.path.exists(os.path.join(_HERE, "aether_seg_b0_gamus.pt")) else "aether_seg_b0.pt"))
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class SegmentationEstimator:
    """Aerial road/building segmenter.

    Uses SegFormer-B0 fine-tuned on GAMUS aerial tiles (background/road/building)
    when the aerial weights file exists (aether_seg_b0_gamus.pt by default, aether_seg_b0.pt as fallback); otherwise falls back to the old ADE20K model.
    """

    def __init__(self):
        self.aerial = os.path.exists(AETHER_WEIGHTS)
        if self.aerial:
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
            cfg = SegformerConfig.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
            cfg.num_labels = 3
            self.model = SegformerForSemanticSegmentation(cfg)
            sd = torch.load(AETHER_WEIGHTS, map_location="cpu")
            self.model.load_state_dict({k: v.float() for k, v in sd.items()})
            self.model.eval()
            print("Loaded aerial-finetuned segmenter (road/building)")
        else:
            self.pipe = pipeline(task="image-segmentation", model="nvidia/segformer-b0-finetuned-ade-512-512",
                                 device=0 if torch.cuda.is_available() else -1)

    def _segment_aerial(self, image: Image.Image) -> np.ndarray:
        rgb = np.array(image.convert("RGB"))
        H, W = rgb.shape[:2]
        T = 512
        if H >= T and W >= T and H * W <= 2048 * 2048:
            return self._segment_aerial_blended(rgb, T)
        return self._segment_aerial_tiled(rgb, T)

    def _segment_aerial_blended(self, rgb: np.ndarray, T: int, stride: int = 256) -> np.ndarray:
        """512 px windows at stride 256, class probabilities blended with a Hann weight.
        Removes the hard seam the non-overlapping tiling left at every 512 px
        (class-change rate across the seam on GAMUS dev tiles 0.170 vs 0.011 elsewhere; blended 0.012)."""
        H, W = rgb.shape[:2]
        acc = np.zeros((3, H, W), np.float32)
        wt = np.zeros((H, W), np.float32)
        win = np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]).astype(np.float32)
        ys = list(range(0, H - T + 1, stride))
        xs = list(range(0, W - T + 1, stride))
        if ys[-1] + T < H:
            ys.append(H - T)
        if xs[-1] + T < W:
            xs.append(W - T)
        for i in ys:
            for j in xs:
                x = torch.tensor(((rgb[i:i + T, j:j + T] / 255.0 - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]
                with torch.no_grad():
                    lg = self.model(pixel_values=x).logits
                p = torch.nn.functional.softmax(torch.nn.functional.interpolate(lg, size=(T, T), mode="bilinear"), 1)[0].numpy()
                acc[:, i:i + T, j:j + T] += p * win
                wt[i:i + T, j:j + T] += win
        pred = (acc / np.maximum(wt, 1e-6)).argmax(0)
        out = np.zeros((H, W), np.uint8)
        out[pred == 1] = 150
        out[pred == 2] = 90
        return out

    def _segment_aerial_tiled(self, rgb: np.ndarray, T: int) -> np.ndarray:
        H, W = rgb.shape[:2]
        out = np.zeros((H, W), np.uint8)
        for i in range(0, H, T):
            for j in range(0, W, T):
                crop = rgb[i:i + T, j:j + T]
                h, w = crop.shape[:2]
                padded = np.pad(crop, ((0, T - h), (0, T - w), (0, 0)), mode="reflect")
                x = torch.tensor(((padded / 255.0 - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]
                with torch.no_grad():
                    lg = self.model(pixel_values=x).logits
                lg = torch.nn.functional.interpolate(lg, size=(T, T), mode="bilinear")
                pred = lg.argmax(1)[0].numpy()[:h, :w]
                tile = np.zeros((h, w), np.uint8)
                tile[pred == 1] = 150   # road
                tile[pred == 2] = 90    # building
                out[i:i + h, j:j + w] = tile
        return out

    def segment_image(self, image: Image.Image) -> np.ndarray:
        """Returns a class map using Aether values (0 bg, 150 road, 90 building, 180 tree)."""
        if self.aerial:
            return self._segment_aerial(image)
        return self._segment_ade(image)

    def _segment_ade(self, image: Image.Image) -> np.ndarray:
        max_size = 1024
        original_size = image.size
        
        if max(image.size) > max_size:
            image = image.copy()
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        # Run inference
        results = self.pipe(image)
        
        # Create an empty class map (default background = 0)
        class_map = np.zeros((image.size[1], image.size[0]), dtype=np.uint8)
        
        for result in results:
            label = result["label"].lower()
            mask = np.array(result["mask"])
            
            # Map ADE20K labels to Aether classes
            # 90 = building, 180 = tree, 150 = road, 0 = background
            mapped_value = 0
            if any(term in label for term in ["building", "house", "edifice", "wall", "skyscraper", "tower"]):
                mapped_value = 90
            elif any(term in label for term in ["tree", "plant", "flora", "grass", "vegetation"]):
                mapped_value = 180
            elif any(term in label for term in ["road", "route", "street", "path", "highway", "sidewalk"]):
                mapped_value = 150
                
            if mapped_value > 0:
                # Where mask is 255 (true), set the mapped_value in our class_map
                # Use np.maximum to prefer the highest value (building > tree > road) if they overlap slightly
                class_map = np.where(mask > 128, mapped_value, class_map)

        # Resize back to original size
        class_map_img = Image.fromarray(class_map).resize(original_size, Image.Resampling.NEAREST)
        return np.array(class_map_img)

# Singleton instance
seg_estimator = None

def get_seg_estimator():
    global seg_estimator
    if seg_estimator is None:
        seg_estimator = SegmentationEstimator()
    return seg_estimator
