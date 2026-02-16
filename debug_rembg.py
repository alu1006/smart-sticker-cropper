
import os
import sys
from rembg import remove, new_session
from PIL import Image
import numpy as np

def test_rembg():
    print("Testing rembg...")
    
    # Create a dummy image (red circle on white)
    img = Image.new("RGB", (300, 300), (255, 255, 255))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    draw.ellipse((50, 50, 250, 250), fill=(255, 0, 0))
    
    models = ["u2net", "isnet-general-use", "isnet-anime"]
    
    for model in models:
        print(f"\nTesting model: {model}")
        try:
            print(f"Creating session for {model}...")
            session = new_session(model)
            print("Session created.")
            
            print("Removing background...")
            output = remove(img, session=session)
            print("Background removed.")
            
            # Check if output has alpha
            if output.mode == "RGBA":
                print("Success: Output has alpha channel.")
            else:
                print("Failure: Output is not RGBA.")
        except Exception as e:
            print(f"FAILED: {e}")

if __name__ == "__main__":
    test_rembg()
