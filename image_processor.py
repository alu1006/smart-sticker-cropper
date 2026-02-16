import io
from PIL import Image
import numpy as np
from rembg import remove, new_session
import cv2

class ImageProcessor:
    def __init__(self):
        self.original_image = None
        self.image_path = None
        self.sessions = {} # Cache for rembg sessions

    def _get_session(self, model_name):
        if model_name not in self.sessions:
            try:
                self.sessions[model_name] = new_session(model_name)
            except Exception as e:
                print(f"Error creating session for {model_name}: {e}")
                return None
        return self.sessions[model_name]

    def load_image(self, path):
        """Loads an image from the specified path."""
        try:
            self.image_path = path
            self.original_image = Image.open(path).convert("RGBA")
            return True, None
        except Exception as e:
            return False, str(e)

    def process_crop(self, crop_box=None, polygon_points=None, remove_bg=True, target_size=None, auto_trim=True, erosion_size=0, color_key_threshold=None, color_key_color=(255, 255, 255), manual_mask=None, model_name="u2net", alpha_matting=False, alpha_matting_foreground_threshold=240, alpha_matting_background_threshold=10, alpha_matting_erode_size=10, ai_threshold=None):
        """
        Process a specific crop area.
        ...
        ai_threshold: int (0-255), threshold for binarizing alpha channel. Lower = keep more.
        """
        if self.original_image is None:
            return None

        img_w, img_h = self.original_image.size
        
        # Create a working copy of the image
        work_img = self.original_image.copy()

        # If polygon points are provided, mask the image first
        x, y, w, h = 0, 0, 0, 0
        cropped = None
        
        if polygon_points:
            # Create mask
            msg_mask = Image.new('L', (img_w, img_h), 0)
            from PIL import ImageDraw
            ImageDraw.Draw(msg_mask).polygon(polygon_points, outline=1, fill=255)
            
            # Apply mask to alpha channel
            empty_img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
            work_img = Image.composite(work_img, empty_img, msg_mask)
            
            # Calculate bounding box from polygon
            xs = [p[0] for p in polygon_points]
            ys = [p[1] for p in polygon_points]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            x, y = int(min_x), int(min_y)
            w, h = int(max_x - min_x), int(max_y - min_y)
            
            # Ensure bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, img_w - x)
            h = min(h, img_h - y)
            
            if w <= 0 or h <= 0:
                return None

            # Crop
            cropped = work_img.crop((x, y, x + w, y + h))
            
        elif crop_box:
            x, y, w, h = crop_box
            # Validate
            if x < 0: x = 0
            if y < 0: y = 0
            if x + w > img_w: w = img_w - x
            if y + h > img_h: h = img_h - y
            w = min(w, img_w - x)
            h = min(h, img_h - y)
            
            if w <= 0 or h <= 0:
                return None
    
            # Crop
            cropped = work_img.crop((x, y, x + w, y + h))
        else:
            return None # No crop defined

        # Keep original crop for restoration
        original_cropped = cropped.copy()

        # AI Background Removal
        if remove_bg:
            try:
                session = self._get_session(model_name)
                # Rembg remove signature: remove(data, alpha_matting=False, alpha_matting_foreground_threshold=240, alpha_matting_background_threshold=10, alpha_matting_erode_size=10, session=None, only_mask=False, post_process_mask=False, bgcolor=None)
                if session:
                    cropped = remove(cropped, session=session, alpha_matting=alpha_matting, alpha_matting_foreground_threshold=alpha_matting_foreground_threshold, alpha_matting_background_threshold=alpha_matting_background_threshold, alpha_matting_erode_size=alpha_matting_erode_size)
                else:
                    # Fallback
                    cropped = remove(cropped, alpha_matting=alpha_matting, alpha_matting_foreground_threshold=alpha_matting_foreground_threshold, alpha_matting_background_threshold=alpha_matting_background_threshold, alpha_matting_erode_size=alpha_matting_erode_size)
            except Exception as e:
                print(f"Error removing background: {e}")
            
            if not cropped.getbbox(): print("[DEBUG] Image empty after AI")

        # AI Confidence / Thresholding
        # Allows user to making faint detections (low alpha) solid, or remove weak detections.
        # ai_threshold: int 0-255. 
        # If set, pixels with alpha >= threshold become 255, others become 0.
        # This helps "strengthen" the detection of faint objects like the "?"
        if ai_threshold is not None and ai_threshold > 0:
             try:
                 img_np = np.array(cropped)
                 if img_np.shape[2] == 4:
                     alpha = img_np[:, :, 3]
                     # Hard threshold
                     thresh_ret = cv2.threshold(alpha, ai_threshold, 255, cv2.THRESH_BINARY)
                     if thresh_ret is None:
                         print("[DEBUG] cv2.threshold returned None!")
                     else:
                         _, alpha_thresh = thresh_ret
                         img_np[:, :, 3] = alpha_thresh
                         cropped = Image.fromarray(img_np)
                 else:
                     print(f"[DEBUG] Image has {img_np.shape[2]} channels, skipping threshold")
             except Exception as e:
                 print(f"Error in AI Threshold: {e}")
                 import traceback
                 traceback.print_exc()

        # Color Key Removal (Strategy 2) - Apply AFTER AI and Manual to clean up residue/halo
        if color_key_threshold is not None:
             cropped = self._apply_color_key(cropped, color_key_color, color_key_threshold)
             if not cropped.getbbox(): print("[DEBUG] Image empty after Color Key")
 
        # Erosion (Strategy 1) - Apply AFTER removal to shrink alpha
        if erosion_size > 0:
            cropped = self._apply_erosion(cropped, erosion_size)
            if not cropped.getbbox(): print("[DEBUG] Image empty after Erosion")

        # Manual Mask (Strategy 3) - Apply manual overrides LAST
        # User request: "Restore should just restore". So this must be the final authority.
        if manual_mask:
            cropped = self._apply_manual_mask(cropped, manual_mask, original_cropped)

        # Auto-trim transparent edges
        if auto_trim:
            cropped = self._trim_transparent(cropped)

        # Resize/Fit
        if target_size:
            cropped = self._fit_to_size(cropped, target_size)

        return cropped

    def detect_objects(self, min_area=1000, padding=10):
        """
        Detects distinct objects in the image using OpenCV contours.
        Returns a list of (x, y, w, h) tuples.
        """
        if self.original_image is None:
            return []

        # Convert to CV2 format (numpy array)
        # PIL RGBA -> numpy array
        img_np = np.array(self.original_image)
        
        # Convert to Grayscale
        if img_np.shape[2] == 4:
            # Use Alpha channel as mask if available? 
            # Often sticker sheets have white background, so thresholding luminance is better.
            # But if it's transparent, alpha is useful.
            # Let's try standard grayscale first.
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGBA2GRAY)
            
            # If image has alpha, we can use it to detect non-transparent regions if that's the case.
            # But usually user scans a sheet, so no alpha yet.
        else:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge Detection / Thresholding
        # Otsu's thresholding usually works well for separating foreground
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Find Contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected_boxes = []
        img_h, img_w = img_np.shape[:2]
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                
                # Add padding
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(img_w - x, w + 2 * padding)
                h = min(img_h - y, h + 2 * padding)
                
                detected_boxes.append((x, y, w, h))
                
        return detected_boxes

    def _apply_manual_mask(self, current_img, mask_img, original_img):
        # Resize mask to current_img size if needed (should match)
        if mask_img.size != current_img.size:
            mask_img = mask_img.resize(current_img.size)
            
        # Convert to numpy
        curr_np = np.array(current_img)
        orig_np = np.array(original_img)
        mask_np = np.array(mask_img.convert("RGB")) # R=Restore, B=Erase
        
        # Red Channel = Restore (Alpha 255, Color from Original)
        restore_mask = mask_np[:, :, 0] > 100
        
        # Blue Channel = Erase (Alpha 0)
        erase_mask = mask_np[:, :, 2] > 100
        
        # Apply Restore
        # Where restore_mask is True, copy RGBA from orig_np
        curr_np[restore_mask] = orig_np[restore_mask]
        
        # Apply Erase
        # Where erase_mask is True, set Alpha to 0
        curr_np[erase_mask, 3] = 0
        
        return Image.fromarray(curr_np)

    def _apply_erosion(self, image, size):
        # Convert to numpy
        img_np = np.array(image)
        
        # Extract alpha
        alpha = img_np[:, :, 3]
        
        # Erode alpha
        kernel = np.ones((size, size), np.uint8)
        eroded_alpha = cv2.erode(alpha, kernel, iterations=1)
        
        # Put back
        img_np[:, :, 3] = eroded_alpha
        
        return Image.fromarray(img_np)

    def _apply_color_key(self, image, color, threshold):
        """
        Applies color keying with soft edge transition (incremental removal).
        """
        img_np = np.array(image.convert("RGBA"))
        
        r, g, b = color
        
        # Calculate Euclidean distance
        # Use float for precision
        diff = np.sqrt(
            (img_np[:, :, 0].astype(float) - r) ** 2 + 
            (img_np[:, :, 1].astype(float) - g) ** 2 + 
            (img_np[:, :, 2].astype(float) - b) ** 2
        )
        
        # Softness range (the "fade" zone)
        # Allows for gradual removal
        softness = 30.0 
        
        # Alpha factor: 
        # 0.0 (Transparent) when diff <= threshold
        # 0.0 -> 1.0 (Fade) when threshold < diff < threshold + softness
        # 1.0 (Opaque) when diff >= threshold + softness
        
        alpha_factor = (diff - threshold) / softness
        alpha_factor = np.clip(alpha_factor, 0, 1)
        
        # Multiply existing alpha by this factor
        current_alpha = img_np[:, :, 3].astype(float)
        new_alpha = current_alpha * alpha_factor
        
        img_np[:, :, 3] = new_alpha.astype(np.uint8)
        
        return Image.fromarray(img_np)

    def _trim_transparent(self, image):
        """Trims transparent borders from the image."""
        bbox = image.getbbox()
        if bbox:
            return image.crop(bbox)
        return image

    def _fit_to_size(self, image, size):
        """
        Fits image within size (width, height) maintaining aspect ratio.
        Does NOT stretch. Centers the image in the target size if needed,
        or just returns the resized image bounded by size.
        User request implies "Max W 370, H 320" etc.
        If strict size (e.g. 240x240) is required, we might need padding.
        
        For "Main: W 240 H 240 (1張)", usually this means the canvas is 240x240.
        """
        target_w, target_h = size
        src_w, src_h = image.size
        
        # Calculate ratio to Fit (Upscale or Downscale)
        ratio = min(target_w / src_w, target_h / src_h)
        new_w = int(src_w * ratio)
        new_h = int(src_h * ratio)
        
        # Resize using LANCZOS for quality
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Create a new canvas of the target size? 
        # Line stickers usually require exact canvas size for the "Main" image (240x240).
        # But "Max W 370 H 320" implies it just needs to be within that box.
        # Let's check the spec accurately.
        # Main: W 240 x H 240. This is usually a strict "canvas size".
        # Let's create a transparent canvas and center the image.
        
        new_img = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
        
        # Center the resized image
        paste_x = (target_w - image.width) // 2
        paste_y = (target_h - image.height) // 2
        
        new_img.paste(image, (paste_x, paste_y), image)
        return new_img
