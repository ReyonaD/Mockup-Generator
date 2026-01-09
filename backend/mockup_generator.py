"""
AI Mockup Generator - Core Generation Logic
Uses Grounding DINO + SAM for text-guided garment detection and design placement.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional, List
import os

# Global model instances - loaded lazily
grounding_dino_model = None
sam_predictor = None


def load_grounding_dino():
    """Load Grounding DINO model for text-guided object detection."""
    global grounding_dino_model

    if grounding_dino_model is not None:
        return grounding_dino_model

    print("Loading Grounding DINO model...")

    try:
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")

        # Clear GPU memory
        if device == "cuda":
            torch.cuda.empty_cache()

        # Load Grounding DINO from HuggingFace
        model_id = "IDEA-Research/grounding-dino-tiny"

        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        model.to(device)

        grounding_dino_model = (processor, model, device)
        print("Grounding DINO loaded successfully!")
        return grounding_dino_model

    except Exception as e:
        print(f"Failed to load Grounding DINO: {e}")
        return None


def load_sam_predictor():
    """Load SAM model for segmentation."""
    global sam_predictor

    if sam_predictor is not None:
        return sam_predictor

    print("Loading SAM model...")

    try:
        import torch
        from segment_anything import sam_model_registry, SamPredictor

        model_dir = Path(__file__).parent / "models"
        model_dir.mkdir(exist_ok=True)

        model_path = model_dir / "sam_vit_b_01ec64.pth"

        # Download model if not exists
        if not model_path.exists():
            print("Downloading SAM model (~375MB)...")
            import urllib.request
            url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
            urllib.request.urlretrieve(url, str(model_path))
            print("SAM model downloaded!")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda":
            torch.cuda.empty_cache()

        sam = sam_model_registry["vit_b"](checkpoint=str(model_path))
        sam.to(device)

        sam_predictor = SamPredictor(sam)
        print("SAM model loaded successfully!")
        return sam_predictor

    except Exception as e:
        print(f"Failed to load SAM: {e}")
        return None


class MockupGenerator:
    """
    Generates realistic mockups by placing designs on blank product images.
    Uses Grounding DINO for text-guided detection and SAM for precise segmentation.
    """

    def __init__(self):
        print("MockupGenerator initialized")
        self._ready = True
        # Target garment types to detect - include color variants for better detection
        self.target_prompts = "black t-shirt . white t-shirt . t-shirt . shirt . hoodie . sweatshirt"

    def is_ready(self) -> bool:
        """Check if the generator is ready to process."""
        return self._ready

    def detect_garments_with_grounding_dino(self, image: np.ndarray, text_prompt: str = None) -> List[dict]:
        """
        Use Grounding DINO to detect garments based on text prompt.
        Returns bounding boxes for detected objects.
        """
        if text_prompt is None:
            text_prompt = self.target_prompts

        dino = load_grounding_dino()
        if dino is None:
            print("Grounding DINO not available, using fallback")
            return []

        processor, model, device = dino

        try:
            import torch

            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            # Process image and text
            inputs = processor(images=pil_image, text=text_prompt, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Detect objects
            with torch.no_grad():
                outputs = model(**inputs)

            # Post-process results - use lower threshold for better detection of dark clothing
            results = processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs["input_ids"],
                threshold=0.18,
                text_threshold=0.18,
                target_sizes=[pil_image.size[::-1]]  # (height, width)
            )[0]

            boxes = results["boxes"].cpu().numpy()
            scores = results["scores"].cpu().numpy()
            labels = results["labels"]

            detections = []
            h, w = image.shape[:2]

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box.astype(int)

                # Clamp to image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                bw = x2 - x1
                bh = y2 - y1

                if bw > 0 and bh > 0:
                    # Filter out detections that are too large (more than 60% of image)
                    area_ratio = (bw * bh) / (w * h)
                    if area_ratio > 0.6:
                        continue

                    # Filter out detections that are too small (less than 2% of image)
                    if area_ratio < 0.02:
                        continue

                    detections.append({
                        'bbox': (x1, y1, bw, bh),
                        'score': float(score),
                        'label': label,
                        'center': (x1 + bw // 2, y1 + bh // 2)
                    })

            print(f"Grounding DINO detected {len(detections)} raw detections")

            # Apply Non-Maximum Suppression to remove duplicate/overlapping detections
            detections = self._apply_nms(detections, iou_threshold=0.5)

            print(f"After NMS: {len(detections)} detections")
            for det in detections:
                print(f"  - {det['label']}: score={det['score']:.2f}, bbox={det['bbox']}")

            # Filter detections to keep only valid t-shirt-like garments
            valid_detections = []
            for det in detections:
                bx, by, bw, bh = det['bbox']
                area = bw * bh
                area_ratio = area / (w * h)

                # Good aspect ratio for t-shirt (roughly square to slightly tall)
                aspect = bh / bw if bw > 0 else 0
                good_aspect = 0.5 < aspect < 2.5

                # Must have reasonable size (at least 5% of image)
                good_size = area_ratio > 0.05

                # For multi-shirt detection, garments should be in upper 70% of image
                # (to avoid detecting pants/jeans as shirts)
                center_y = by + bh // 2
                is_upper_area = center_y < h * 0.70

                if good_aspect and good_size and is_upper_area:
                    valid_detections.append(det)
                    print(f"  Valid garment: {det['label']}, bbox={det['bbox']}")

            # Determine if this is a true multi-shirt mockup or a single-garment image
            # Multi-shirt: multiple garments of SIMILAR SIZE scattered across image
            # Single-garment: one dominant garment (possibly with false detections)

            if len(valid_detections) > 1:
                # Check if detections are similar in size (true multi-shirt)
                areas = [(d['bbox'][2] * d['bbox'][3]) for d in valid_detections]
                max_area = max(areas)
                min_area = min(areas)

                # If largest is more than 3x the smallest, likely not a true multi-shirt
                # (e.g., main shirt vs small false detection)
                size_ratio = max_area / min_area if min_area > 0 else 999

                # Also check if they're horizontally distributed (multi-shirt layout)
                x_positions = [d['bbox'][0] + d['bbox'][2]//2 for d in valid_detections]
                x_spread = max(x_positions) - min(x_positions)
                horizontal_spread = x_spread / w

                is_true_multi_shirt = size_ratio < 3.0 and horizontal_spread > 0.3

                # For true multi-shirt: most detections should have similar "t-shirt" labels
                # False detections on model photos often have "hoodie" label for hair, etc.
                tshirt_count = sum(1 for d in valid_detections
                                   if 't-shirt' in d['label'].lower() or 't - shirt' in d['label'].lower())
                tshirt_ratio = tshirt_count / len(valid_detections)

                if is_true_multi_shirt and tshirt_ratio >= 0.8:
                    # This is a true multi-shirt layout (most detections are t-shirts)
                    print(f"Multi-shirt image detected: {len(valid_detections)} shirts (size_ratio={size_ratio:.1f}, h_spread={horizontal_spread:.2f}, tshirt_ratio={tshirt_ratio:.2f})")
                    return valid_detections
                else:
                    # Not a true multi-shirt - check if it's a model photo
                    # Look for a centered t-shirt with a color label
                    img_center_x = w // 2
                    for det in valid_detections:
                        label_lower = det['label'].lower()
                        det_center_x = det['bbox'][0] + det['bbox'][2] // 2
                        is_centered = abs(det_center_x - img_center_x) < w * 0.25  # Within 25% of center
                        has_color_label = any(color in label_lower for color in ['white', 'black', 'red', 'blue', 'green', 'pink', 'gray', 'grey'])
                        is_tshirt_label = 't-shirt' in label_lower or 't - shirt' in label_lower or 'shirt' in label_lower

                        # If we have a centered t-shirt with a color label, it's likely a model photo
                        if is_centered and has_color_label and is_tshirt_label:
                            print(f"Model photo detected: centered {det['label']} found")
                            return [det]

                    # Otherwise return only the best/largest
                    best = max(valid_detections, key=lambda d: d['bbox'][2] * d['bbox'][3])
                    print(f"Single garment image (false multi-detect filtered): {best['label']}")
                    return [best]

            # If only one, return it
            if valid_detections:
                return valid_detections

            # Fallback to best detection if no valid ones
            if detections:
                best = max(detections, key=lambda d: d['score'])
                print(f"Using best detection as fallback: {best['label']}")
                return [best]

            return detections

        except Exception as e:
            print(f"Error in Grounding DINO detection: {e}")
            import traceback
            traceback.print_exc()
            return []

    def segment_with_sam(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Use SAM to get precise segmentation mask for a bounding box.
        """
        predictor = load_sam_predictor()
        if predictor is None:
            # Return rectangular mask as fallback
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            x, y, bw, bh = bbox
            mask[y:y+bh, x:x+bw] = True
            return mask

        try:
            import torch

            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Set image
            predictor.set_image(image_rgb)

            # Convert bbox to SAM format (x1, y1, x2, y2)
            x, y, bw, bh = bbox
            box = np.array([x, y, x + bw, y + bh])

            # Predict mask
            masks, scores, _ = predictor.predict(
                box=box,
                multimask_output=True
            )

            # Use the mask with highest score
            best_idx = np.argmax(scores)
            mask = masks[best_idx]

            return mask

        except Exception as e:
            print(f"Error in SAM segmentation: {e}")
            # Return rectangular mask as fallback
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            x, y, bw, bh = bbox
            mask[y:y+bh, x:x+bw] = True
            return mask

    def get_garment_masks(self, image: np.ndarray) -> List[dict]:
        """
        Detect garments using Grounding DINO + SAM.
        """
        # Step 1: Detect garments with Grounding DINO
        detections = self.detect_garments_with_grounding_dino(image)

        if not detections:
            print("No garments detected by Grounding DINO, using center fallback")
            return self._center_based_detection(image)

        # Step 2: Get precise segmentation for each detection with SAM
        garments = []
        for det in detections:
            mask = self.segment_with_sam(image, det['bbox'])

            garments.append({
                'mask': mask,
                'bbox': det['bbox'],
                'area': np.sum(mask),
                'center': det['center'],
                'score': det['score'],
                'label': det['label']
            })

        # Sort by score (highest first)
        garments.sort(key=lambda x: x['score'], reverse=True)

        return garments

    def _calculate_iou(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union between two boxes (x, y, w, h format)."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Convert to x1, y1, x2, y2 format
        box1_x2 = x1 + w1
        box1_y2 = y1 + h1
        box2_x2 = x2 + w2
        box2_y2 = y2 + h2

        # Calculate intersection
        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(box1_x2, box2_x2)
        inter_y2 = min(box1_y2, box2_y2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)

        # Calculate union
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def _apply_nms(self, detections: List[dict], iou_threshold: float = 0.5) -> List[dict]:
        """Apply Non-Maximum Suppression to remove overlapping detections."""
        if not detections:
            return []

        # Sort by score (highest first)
        detections = sorted(detections, key=lambda x: x['score'], reverse=True)

        keep = []
        while detections:
            # Take the highest scoring detection
            best = detections.pop(0)
            keep.append(best)

            # Remove detections that overlap too much with the best one
            detections = [
                det for det in detections
                if self._calculate_iou(best['bbox'], det['bbox']) < iou_threshold
            ]

        return keep

    def _center_based_detection(self, image: np.ndarray) -> List[dict]:
        """
        Fallback: Simple center-based detection for standard mockups.
        Creates a large bbox covering the assumed t-shirt area.
        """
        h, w = image.shape[:2]

        # Create a large bbox that covers typical t-shirt area
        # This simulates what DINO would detect for a centered t-shirt
        bbox_w = int(w * 0.70)  # 70% of image width
        bbox_h = int(h * 0.75)  # 75% of image height
        bbox_x = (w - bbox_w) // 2  # Centered
        bbox_y = int(h * 0.08)  # Start 8% from top

        mask = np.zeros((h, w), dtype=bool)
        mask[bbox_y:bbox_y+bbox_h, bbox_x:bbox_x+bbox_w] = True

        bbox = (bbox_x, bbox_y, bbox_w, bbox_h)

        print(f"Using center-based fallback: bbox={bbox}")

        return [{
            'mask': mask,
            'bbox': bbox,
            'area': bbox_w * bbox_h,
            'center': (bbox_x + bbox_w//2, bbox_y + bbox_h//2),
            'score': 1.0,
            'label': 'fallback'
        }]

    def estimate_rotation(self, mask: np.ndarray, bbox: tuple, image: np.ndarray = None, is_multi_shirt: bool = False) -> float:
        """
        Estimate the rotation angle of a garment from its mask.
        Uses PCA on the mask to find the principal axis orientation.
        """
        x, y, w, h = bbox

        # For single-garment images (model photos or single flat-lay), don't rotate
        if image is not None and not is_multi_shirt:
            img_h, img_w = image.shape[:2]
            area_ratio = (w * h) / (img_w * img_h)
            # If garment takes up more than 20% of image, it's likely a single main shirt
            if area_ratio > 0.20:
                return 0.0

        # For multi-shirt mockups, calculate rotation from collar tips
        if is_multi_shirt:
            try:
                # Get contours from mask
                mask_uint8 = (mask.astype(np.uint8) * 255)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if not contours:
                    return 0.0

                largest_contour = max(contours, key=cv2.contourArea)

                # Get bounding rect to find center
                bx, by, bw, bh = cv2.boundingRect(largest_contour)
                center_x = bx + bw // 2

                # Get contour points
                contour_points = largest_contour.reshape(-1, 2)  # (x, y) format

                # Split into left and right halves
                left_points = contour_points[contour_points[:, 0] < center_x]
                right_points = contour_points[contour_points[:, 0] >= center_x]

                if len(left_points) == 0 or len(right_points) == 0:
                    return 0.0

                # Find topmost point in each half (smallest y = collar tips)
                left_top_idx = np.argmin(left_points[:, 1])
                right_top_idx = np.argmin(right_points[:, 1])

                left_tip = left_points[left_top_idx]
                right_tip = right_points[right_top_idx]

                # Calculate angle from collar line
                dx = right_tip[0] - left_tip[0]
                dy = right_tip[1] - left_tip[1]

                if dx == 0:
                    return 0.0

                rotation = np.degrees(np.arctan2(dy, dx))

                # Only apply rotation if it's significant (more than 2 degrees)
                if abs(rotation) < 2:
                    return 0.0

                # Apply dampening factor (90% of detected rotation for more natural effect)
                rotation = rotation * 0.9

                # Limit rotation to reasonable range
                rotation = max(-15, min(15, rotation))

                return rotation

            except Exception as e:
                print(f"Error calculating rotation: {e}")
                return 0.0

        return 0.0

    def get_print_area_from_mask(self, mask: np.ndarray, bbox: Tuple[int, int, int, int], image_shape: Tuple[int, int] = None, is_multi_shirt: bool = False) -> Tuple[int, int, int, int]:
        """
        Calculate the optimal print area within a garment mask.
        Uses collar tips for multi-shirt mockups, SAM mask bounds for model photos.
        """
        x, y, w, h = bbox
        img_h, img_w = image_shape[:2] if image_shape is not None else (mask.shape[0], mask.shape[1])

        # Check if this is a model photo (single garment taking significant portion of image)
        is_model_photo = False
        if image_shape is not None and not is_multi_shirt:
            area_ratio = (w * h) / (img_w * img_h)
            if area_ratio > 0.20:
                is_model_photo = True

        # For model photos, use SAM mask bounding box
        if is_model_photo:
            # Get the actual mask bounds from SAM
            mask_uint8 = (mask.astype(np.uint8) * 255)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                bx, by, bw, bh = cv2.boundingRect(largest_contour)

                # Place design in center-upper portion of the detected garment
                # Design width = 55% of garment width, height = 60% of garment height
                print_w = int(bw * 0.55)
                print_h = int(bh * 0.60)

                # Center horizontally, place in upper-middle area (25% down from top)
                print_x = bx + (bw - print_w) // 2
                print_y = by + int(bh * 0.25)

                # Keep within image bounds
                print_x = max(0, min(print_x, img_w - print_w))
                print_y = max(0, min(print_y, img_h - print_h))

                return (print_x, print_y, print_w, print_h)

        # For multi-shirt and flat-lay mockups, use collar-based approach
        # Get contours to find collar tips
        mask_uint8 = (mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Default values
        collar_center_x = x + w // 2
        collar_center_y = y
        collar_distance = w * 0.3  # Default fallback
        perp_angle = np.pi / 2  # Straight down

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)

            # Get bounding rect for dimensions
            bx, by, bw, bh = cv2.boundingRect(largest_contour)

            # Find collar tips (topmost points in left and right halves)
            contour_points = largest_contour.reshape(-1, 2)
            center_x_contour = bx + bw // 2

            left_points = contour_points[contour_points[:, 0] < center_x_contour]
            right_points = contour_points[contour_points[:, 0] >= center_x_contour]

            if len(left_points) > 0 and len(right_points) > 0:
                left_top_idx = np.argmin(left_points[:, 1])
                right_top_idx = np.argmin(right_points[:, 1])

                left_tip = left_points[left_top_idx]
                right_tip = right_points[right_top_idx]

                # Center X is midpoint of collar tips
                collar_center_x = (left_tip[0] + right_tip[0]) // 2
                collar_center_y = (left_tip[1] + right_tip[1]) // 2

                # Calculate the collar line angle
                dx = right_tip[0] - left_tip[0]
                dy = right_tip[1] - left_tip[1]
                collar_angle = np.arctan2(dy, dx)  # Angle of collar line

                # Perpendicular direction (90 degrees from collar line, pointing down)
                perp_angle = collar_angle + np.pi / 2

                # Collar distance (euclidean) for proportional sizing
                collar_distance = np.sqrt(dx**2 + dy**2)

        # Print area: use collar distance for consistent sizing across all mockup types
        # Design width = 1.5x collar distance, height = 1.6x (slightly taller than wide)
        print_w = int(collar_distance * 1.5)
        print_h = int(collar_distance * 1.6)

        # Calculate where the perpendicular line from collar midpoint ends
        # This is where the TOP of the design should start
        offset_to_design_top = int(collar_distance * 0.9)

        # Calculate the point where design TOP should be placed
        design_top_x = collar_center_x + int(np.cos(perp_angle) * offset_to_design_top)
        design_top_y = collar_center_y + int(np.sin(perp_angle) * offset_to_design_top)

        # print_x, print_y is top-left corner of design
        # Design top center is at (design_top_x, design_top_y)
        # So top-left is shifted left by half width
        print_x = design_top_x - print_w // 2
        print_y = design_top_y

        # Keep within image bounds
        print_x = max(0, min(print_x, img_w - print_w))
        print_y = max(0, min(print_y, img_h - print_h))

        return (print_x, print_y, print_w, print_h)

    def crop_to_content(self, design: np.ndarray) -> np.ndarray:
        """
        Crop design image to its actual content bounds, removing transparent padding.
        """
        if design.shape[2] == 4:
            # Use alpha channel to find content bounds
            alpha = design[:, :, 3]
            # Find rows/cols with significant visible content (at least 50 pixels with alpha > 128)
            min_pixels = max(50, design.shape[1] // 100)  # At least 50 or 1% of width
            row_counts = np.sum(alpha > 128, axis=1)
            col_counts = np.sum(alpha > 128, axis=0)
            rows = row_counts >= min_pixels
            cols = col_counts >= min_pixels

            if not np.any(rows) or not np.any(cols):
                # Fallback to any pixel > 128
                rows = np.any(alpha > 128, axis=1)
                cols = np.any(alpha > 128, axis=0)
                if not np.any(rows) or not np.any(cols):
                    return design

            # Find bounding box of content
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]

            # Crop to content bounds
            cropped = design[y_min:y_max+1, x_min:x_max+1]
            return cropped
        else:
            # For non-alpha images, try to detect white/near-white background
            gray = cv2.cvtColor(design, cv2.COLOR_BGR2GRAY)
            # Find non-white pixels (assuming white background)
            rows = np.any(gray < 250, axis=1)
            cols = np.any(gray < 250, axis=0)

            if not np.any(rows) or not np.any(cols):
                return design

            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]

            cropped = design[y_min:y_max+1, x_min:x_max+1]
            return cropped

    def place_design_on_garment(
        self,
        image: np.ndarray,
        design: np.ndarray,
        mask: np.ndarray,
        bbox: Tuple[int, int, int, int],
        rotation: float = 0,
        is_multi_shirt: bool = False
    ) -> np.ndarray:
        """
        Place a design on a single garment with proper rotation and masking.
        """
        result = image.copy()

        # Crop design to actual content (remove transparent padding)
        design = self.crop_to_content(design)

        # Get print area (pass image shape for model photo detection)
        print_area = self.get_print_area_from_mask(mask, bbox, image.shape, is_multi_shirt)
        px, py, pw, ph = print_area

        # Calculate design size maintaining aspect ratio
        design_h, design_w = design.shape[:2]
        design_aspect = design_w / design_h
        area_aspect = pw / ph

        if design_aspect > area_aspect:
            new_w = pw  # Fill 100% of print area width
            new_h = int(new_w / design_aspect)
        else:
            new_h = ph  # Fill 100% of print area height
            new_w = int(new_h * design_aspect)

        # Minimum size check
        new_w = max(new_w, 50)
        new_h = max(new_h, 50)

        # Resize design
        design_resized = cv2.resize(design, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Apply rotation if needed
        if abs(rotation) > 1:
            center = (new_w // 2, new_h // 2)
            rot_matrix = cv2.getRotationMatrix2D(center, -rotation, 1.0)

            cos = abs(rot_matrix[0, 0])
            sin = abs(rot_matrix[0, 1])
            new_w_rot = int(new_h * sin + new_w * cos)
            new_h_rot = int(new_h * cos + new_w * sin)

            rot_matrix[0, 2] += (new_w_rot - new_w) / 2
            rot_matrix[1, 2] += (new_h_rot - new_h) / 2

            design_resized = cv2.warpAffine(
                design_resized, rot_matrix, (new_w_rot, new_h_rot),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0) if design_resized.shape[2] == 4 else (255, 255, 255)
            )
            new_w, new_h = new_w_rot, new_h_rot

            # After rotation, crop to actual content to remove transparent padding
            if design_resized.shape[2] == 4:
                alpha = design_resized[:, :, 3]
                # Find rows/cols with significant visible content (at least 20 pixels with alpha > 128)
                row_counts = np.sum(alpha > 128, axis=1)
                col_counts = np.sum(alpha > 128, axis=0)
                rows = row_counts >= 20
                cols = col_counts >= 20
                if np.any(rows) and np.any(cols):
                    y_min, y_max = np.where(rows)[0][[0, -1]]
                    x_min, x_max = np.where(cols)[0][[0, -1]]
                    design_resized = design_resized[y_min:y_max+1, x_min:x_max+1]
                    new_h, new_w = design_resized.shape[:2]

        # Calculate position - center horizontally, align top vertically
        pos_x = px + (pw - new_w) // 2
        pos_y = py  # Design top touches box top

        # Ensure we don't go out of bounds
        img_h, img_w = image.shape[:2]
        if pos_x < 0:
            design_resized = design_resized[:, -pos_x:]
            new_w = design_resized.shape[1]
            pos_x = 0
        if pos_y < 0:
            design_resized = design_resized[-pos_y:, :]
            new_h = design_resized.shape[0]
            pos_y = 0
        if pos_x + new_w > img_w:
            new_w = img_w - pos_x
            design_resized = design_resized[:, :new_w]
        if pos_y + new_h > img_h:
            new_h = img_h - pos_y
            design_resized = design_resized[:new_h, :]

        if new_w <= 0 or new_h <= 0:
            return result

        # Get ROI
        roi = result[pos_y:pos_y+new_h, pos_x:pos_x+new_w]

        # Handle alpha channel
        if len(design_resized.shape) == 3 and design_resized.shape[2] == 4:
            design_rgb = design_resized[:, :, :3]
            design_alpha = design_resized[:, :, 3] / 255.0

            # Mask with garment mask
            garment_roi = mask[pos_y:pos_y+new_h, pos_x:pos_x+new_w].astype(np.float32)
            combined_alpha = design_alpha * garment_roi

            for c in range(3):
                roi[:, :, c] = (
                    roi[:, :, c] * (1 - combined_alpha) +
                    design_rgb[:, :, c] * combined_alpha
                ).astype(np.uint8)
        else:
            design_rgb = design_resized if len(design_resized.shape) == 3 else cv2.cvtColor(design_resized, cv2.COLOR_GRAY2BGR)

            gray = cv2.cvtColor(design_rgb, cv2.COLOR_BGR2GRAY)
            _, alpha_mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
            alpha_mask = alpha_mask / 255.0

            garment_roi = mask[pos_y:pos_y+new_h, pos_x:pos_x+new_w].astype(np.float32)
            combined_alpha = alpha_mask * garment_roi

            for c in range(3):
                roi[:, :, c] = (
                    roi[:, :, c] * (1 - combined_alpha) +
                    design_rgb[:, :, c] * combined_alpha
                ).astype(np.uint8)

        result[pos_y:pos_y+new_h, pos_x:pos_x+new_w] = roi
        return result

    def generate(
        self,
        blank_path: str,
        design_path: str,
        output_path: str,
        print_area: Optional[Tuple[int, int, int, int]] = None
    ) -> str:
        """
        Generate a mockup by placing the design on all detected garments.
        """
        # Load blank image
        blank = cv2.imread(blank_path)
        if blank is None:
            raise ValueError(f"Could not load blank image: {blank_path}")

        blank_h, blank_w = blank.shape[:2]
        print(f"Blank image size: {blank_w}x{blank_h}")

        # Load design with alpha channel
        design = cv2.imread(design_path, cv2.IMREAD_UNCHANGED)
        if design is None:
            raise ValueError(f"Could not load design image: {design_path}")

        print(f"Design image size: {design.shape[1]}x{design.shape[0]}")

        # Detect garments using Grounding DINO + SAM
        garments = self.get_garment_masks(blank)

        if not garments:
            print("No garments detected, using center placement")
            garments = self._center_based_detection(blank)

        print(f"Processing {len(garments)} garment(s)")

        # Determine if this is a multi-shirt image
        is_multi_shirt = len(garments) > 1

        # Place design on each detected garment
        result = blank.copy()
        for i, garment in enumerate(garments):
            label = garment.get('label', 'unknown')
            print(f"Processing garment {i+1}/{len(garments)}: {label}")

            # Estimate rotation (enable for multi-shirt mockups)
            rotation = self.estimate_rotation(garment['mask'], garment['bbox'], blank, is_multi_shirt)
            print(f"  Estimated rotation: {rotation:.1f}°")

            # Place design
            result = self.place_design_on_garment(
                result,
                design,
                garment['mask'],
                garment['bbox'],
                rotation,
                is_multi_shirt
            )

        # Save result
        cv2.imwrite(output_path, result)
        print(f"Mockup saved to: {output_path}")

        return output_path


# Simple test
if __name__ == "__main__":
    generator = MockupGenerator()
    print(f"Generator ready: {generator.is_ready()}")
