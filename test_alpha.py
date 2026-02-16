from rembg import remove, new_session
from PIL import Image
import numpy as np
import os

img_path = "/Users/alu/python/裁切去背圖片/sticker_01.png"

if not os.path.exists(img_path):
    print("Image not found, using placeholder")
    # Create dummy image with a faint circle
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    # ... actually better to use real file if possible, or just skip
    exit()

img = Image.open(img_path).convert("RGBA")
session = new_session("u2net")
output = remove(img, session=session)

alpha = np.array(output)[:, :, 3]
unique = np.unique(alpha)
print(f"Unique Alpha Values Count: {len(unique)}")
print(f"Sample values: {unique[::len(unique)//20 if len(unique) > 20 else 1]}")
print(f"Has intermediate values (not just 0 and 255): {len(unique) > 2}")
