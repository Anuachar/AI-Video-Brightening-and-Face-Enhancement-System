import os
import cv2
import numpy as np
from tqdm import tqdm
from moviepy.editor import ImageSequenceClip
from gfpgan import GFPGANer
from realesrgan.archs.rrdbnet_arch import RRDBNet
from realesrgan.utils import RealESRGANer
import torch

# ========== Load GFPGAN Model ==========
gfpganer = GFPGANer(
    model_path='experiments/pretrained_models/GFPGANv1.3.pth',
    upscale=1,
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=None
)

# ========== Enhance Frame (Only Brightness + Face Restoration) ==========
def enhance_frame(frame, brightness=30, contrast=1.3, gamma=1.1, apply_gfpgan=True):
    frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)

    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
    frame = cv2.LUT(frame, table)

    overlay = np.full(frame.shape, (30, 60, 80), dtype='uint8')
    frame = cv2.addWeighted(frame, 0.9, overlay, 0.1, 0)

    if apply_gfpgan:
        try:
            _, _, restored_image = gfpganer.enhance(
                frame,
                has_aligned=False,
                only_center_face=False,
                paste_back=True
            )
            if isinstance(restored_image, np.ndarray):
                frame = restored_image
        except Exception as e:
            print(f"GFPGAN failed on a frame: {e}")

    return frame

# ========== Auto Output Name ==========
def get_next_output_name(folder_path, base_name="brightoutput", ext=".mp4"):
    i = 1
    while True:
        filename = f"{base_name}{i}{ext}"
        full_path = os.path.join(folder_path, filename)
        if not os.path.exists(full_path):
            return full_path
        i += 1

# ========== Main Video Processing ==========
def process_video(input_path, extract_all=True, fixed_frame_count=0):
    base_dir = os.path.dirname(input_path)
    frame_dir = os.path.join(base_dir, "bright_frames")
    os.makedirs(frame_dir, exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n🎞 Total frames: {total_frames} | FPS: {fps:.2f}")

    selected_indices = None
    if not extract_all and fixed_frame_count > 0:
        selected_indices = np.linspace(0, total_frames - 1, fixed_frame_count, dtype=int).tolist()
        print(f"📌 Extracting {fixed_frame_count} frames evenly.")

    bright_frame_paths = []
    frame_index = 0
    saved_index = 0

    print("\n✨ Processing brightening + face restoration...")
    with tqdm(total=total_frames if extract_all else fixed_frame_count, desc="🔧 Enhancing") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if extract_all or frame_index in selected_indices:
                enhanced = enhance_frame(frame)
                frame_path = os.path.join(frame_dir, f"frame_{saved_index:04d}.png")
                cv2.imwrite(frame_path, enhanced)
                bright_frame_paths.append(frame_path)
                saved_index += 1
                pbar.update(1)

            frame_index += 1

    cap.release()

    if not bright_frame_paths:
        print("❌ No frames extracted.")
        return None

    print("\n🎬 Creating final video...")
    output_path = get_next_output_name(base_dir)
    fps_out = fps if extract_all else min(3, fixed_frame_count)
    clip = ImageSequenceClip(bright_frame_paths, fps=fps_out)
    clip.write_videofile(output_path, codec='libx264', audio=False)
    print(f"✅ Final video saved at: {output_path}")
    return output_path

# ========== Optional Final Enhancement (Improved) ==========
def enhance_video_quality(video_path):
    print("\n✨ Starting Real-ESRGAN enhancement...")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    temp_dir = os.path.join(os.path.dirname(video_path), "temp_frames_for_enhance")
    enhanced_dir = os.path.join(os.path.dirname(video_path), "final_hd_enhanced_frames")
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(enhanced_dir, exist_ok=True)

    print("\n📤 Extracting frames from video...")
    temp_paths = []
    index = 0
    with tqdm(total=total, desc="📸 Extracting") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            temp_path = os.path.join(temp_dir, f"frame_{index:04d}.png")
            cv2.imwrite(temp_path, frame)
            temp_paths.append(temp_path)
            index += 1
            pbar.update(1)
    cap.release()

    print("\n⚙️ Loading Real-ESRGAN model...")
    model = RRDBNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, scale=4)
    upsampler = RealESRGANer(
        scale=4,
        model_path="models/RealESRGAN_x4plus.pth",
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=False
    )

    print("\n🔧 Enhancing frames with Real-ESRGAN...")
    enhanced_paths = []
    for idx, path in tqdm(enumerate(temp_paths), total=len(temp_paths), desc="🌟 Upscaling"):
        try:
            img = cv2.imread(path)
            output, _ = upsampler.enhance(img, outscale=4)
            if isinstance(output, np.ndarray):
                out_path = os.path.join(enhanced_dir, f"enhanced_{idx:04d}.png")
                cv2.imwrite(out_path, output)
                enhanced_paths.append(out_path)
            else:
                print(f"❌ Frame {idx} enhancement failed: output is not an image.")
        except Exception as e:
            print(f"❌ Failed to enhance frame {idx}: {e}")

    print("\n🎞 Rebuilding video from enhanced frames...")
    final_path = get_next_output_name(os.path.dirname(video_path), base_name="final_enhanced_output")
    clip = ImageSequenceClip(enhanced_paths, fps=fps)
    clip.write_videofile(final_path, codec='libx264', audio=False)
    print(f"✅ Final HD enhanced video saved at: {final_path}")

# ========== Start Script ==========
if __name__ == "__main__":
    input_path = input("📂 Enter full path to video file (.mp4): ").strip('"')

    if not os.path.exists(input_path):
        print("❌ File not found.")
        exit()

    print("\n🎯 Do you want to:")
    print("1️⃣ Extract all frames")
    print("2️⃣ Fix number of frames to extract")
    mode = input("Enter 1 or 2: ").strip()

    output_vid = None
    if mode == '1':
        output_vid = process_video(input_path, extract_all=True)
    elif mode == '2':
        try:
            count = int(input("🧮 Enter number of frames to extract: "))
            if count <= 0:
                print("❌ Frame count must be greater than 0.")
            else:
                output_vid = process_video(input_path, extract_all=False, fixed_frame_count=count)
        except ValueError:
            print("❌ Invalid number.")
    else:
        print("❌ Invalid choice.")

    if output_vid:
        choice = input("\n🌈 Do you want to further enhance the final video quality? (y/n): ").lower().strip()
        if choice == 'y':
            enhance_video_quality(output_vid)
