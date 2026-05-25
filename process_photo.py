from rembg import remove
from PIL import Image
import numpy as np

input_path  = r"D:\Perosnal\Practice Projects\KashanAsimCV\MujtabaAsimCV\ChatGPT Image May 25, 2026 at 09_12_56 PM.png"
output_path = r"D:\Perosnal\Practice Projects\KashanAsimCV\MujtabaAsimCV\mujtaba-headshot.png"

print("Loading image...")
img = Image.open(input_path).convert("RGBA")
w, h = img.size
print(f"Original size: {w}x{h}")

print("Removing background...")
img_no_bg = remove(img)
print("Done.")

# Zoom in: upper 58% height, 6% horizontal margin
cropped = img_no_bg.crop((int(w*0.06), 0, int(w*0.94), int(h*0.58)))

# Square canvas, centred
cw, ch = cropped.size
side   = max(cw, ch)
square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
square.paste(cropped, ((side - cw)//2, (side - ch)//2))
square = square.resize((600, 600), Image.LANCZOS)

# --- Vectorised gradient background ---
SIZE = 600
y_idx, x_idx = np.mgrid[0:SIZE, 0:SIZE]

# Diagonal blend: top-left #312e81 → bottom-right #07071a
t = (x_idx + y_idx) / (2 * SIZE)          # 0..1
r_base = (49  * (1-t) + 7  * t).astype(np.uint8)
g_base = (46  * (1-t) + 7  * t).astype(np.uint8)
b_base = (129 * (1-t) + 26 * t).astype(np.uint8)

# Radial glow centred on face (upper-centre)
cx, cy   = SIZE//2, int(SIZE*0.32)
dist     = np.sqrt((x_idx-cx)**2 + (y_idx-cy)**2) / 360
glow     = np.clip(1 - dist, 0, 1)

r_out = np.clip(r_base + (glow * 35).astype(np.uint8), 0, 255).astype(np.uint8)
g_out = np.clip(g_base + (glow * 18).astype(np.uint8), 0, 255).astype(np.uint8)
b_out = np.clip(b_base + (glow * 70).astype(np.uint8), 0, 255).astype(np.uint8)
a_out = np.full((SIZE, SIZE), 255, dtype=np.uint8)

bg_arr = np.stack([r_out, g_out, b_out, a_out], axis=2)
bg = Image.fromarray(bg_arr, "RGBA")

result = Image.alpha_composite(bg, square).convert("RGB")
result.save(output_path, "PNG")
print(f"Saved → {output_path}")
