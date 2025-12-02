import cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import subprocess, os, sys

# ------------- CONFIG -------------
ASCII_CHARS = "@%#*+=-:. "        #grayscale ramp
FINAL_W, FINAL_H = 1080, 570      #output resolution
OUTPUT_WIDTH_CHARS = 160          #caracter total
HEIGHT_SCALE = 1.0                #font hight
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_SIZE = 16                    #px
WIDTH_SCALE = 1.0                 #Horizontal)
TMP_DIR = "ascii_frames"

# ------------- Helpers -------------
def load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception as e:
        print("⚠ Gagal load font:", path, "-> fallback ke default monospace")
        return ImageFont.load_default()

def frame_to_ascii_lines(frame_bgr, out_w_chars=OUTPUT_WIDTH_CHARS):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    out_h_chars = max(1, int((h / w) * out_w_chars * HEIGHT_SCALE))

    resized = cv2.resize(gray, (out_w_chars, out_h_chars), interpolation=cv2.INTER_AREA)
    lines = []
    for y in range(out_h_chars):
        row = resized[y]
        # convert pixel to ascii
        line_chars = []
        for px in row:
            px_i = int(px)
            idx = px_i * len(ASCII_CHARS) // 256
            if idx >= len(ASCII_CHARS):
                idx = len(ASCII_CHARS) - 1
            line_chars.append(ASCII_CHARS[idx])
        lines.append("".join(line_chars))
    return lines

def ascii_lines_to_image(lines, font, width_scale=WIDTH_SCALE, fill=(255,255,255), bg=(0,0,0)):
    # precise char box
    bbox = font.getbbox("A")
    char_w = bbox[2] - bbox[0]
    char_h = bbox[3] - bbox[1]

    spaced_char_w = int(char_w * width_scale)
    cols = max(len(l) for l in lines) if lines else 0
    rows = len(lines)

    img_w = cols * spaced_char_w
    img_h = rows * char_h

    if img_w < 1: img_w = 1
    if img_h < 1: img_h = 1

    img = Image.new("RGB", (img_w, img_h), color=bg)
    draw = ImageDraw.Draw(img)

    for i, line in enumerate(lines):
        y = i * char_h
        x = 0
       
        for ch in line:
            draw.text((x, y), ch, font=font, fill=fill)
            x += spaced_char_w

    w, h = img.size
    if w % 2 != 0 or h % 2 != 0:
        w_even = w - (w % 2)
        h_even = h - (h % 2)
        if w_even < 2: w_even = 2
        if h_even < 2: h_even = 2
        img = img.resize((w_even, h_even), Image.LANCZOS)

    return np.array(img)

def scale_and_center_to_canvas(img_np, canvas_w=FINAL_W, canvas_h=FINAL_H, bg=(0,0,0)):
    h, w = img_np.shape[:2]
    scale = min(canvas_w / w, canvas_h / h, 1.0)
    new_w = int(w * scale)
    new_h = int(h * scale)
    if new_w < 1: new_w = 1
    if new_h < 1: new_h = 1

    img_resized = cv2.resize(img_np, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    if new_w % 2 != 0 or new_h % 2 != 0:
        new_w -= (new_w % 2)
        new_h -= (new_h % 2)
        img_resized = cv2.resize(img_resized, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = bg
    x = (canvas_w - new_w) // 2
    y = (canvas_h - new_h) // 2
    canvas[y:y+new_h, x:x+new_w] = img_resized
    return canvas

# ------------- Main -------------
def main(video_path):
    if not os.path.exists(video_path):
        print("FILE NOT FOUND:", video_path); return

    os.makedirs(TMP_DIR, exist_ok=True)
    font = load_font(FONT_PATH, FONT_SIZE)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    i = 0
    print("Converting frame to ASCII...")

    while True:
        ret, frame = cap.read()
        if not ret: break

        lines = frame_to_ascii_lines(frame, out_w_chars=OUTPUT_WIDTH_CHARS)
        ascii_img = ascii_lines_to_image(lines, font, width_scale=WIDTH_SCALE)

        final = scale_and_center_to_canvas(ascii_img, FINAL_W, FINAL_H)
        out_path = os.path.join(TMP_DIR, f"frame_{i:05d}.png")
        cv2.imwrite(out_path, final)
        i += 1

    cap.release()
    print("ffmpeg prosess...")

    subprocess.run([
        "ffmpeg","-y",
        "-framerate", str(int(fps)),
        "-i", os.path.join(TMP_DIR, "frame_%05d.png"),
        "-c:v","libx264","-pix_fmt","yuv420p",
        "ascii_output.mp4"
    ], check=True)

    print(" Done ")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 ascii_video.py /path/video.mp4")
        sys.exit(1)
    main(sys.argv[1])
