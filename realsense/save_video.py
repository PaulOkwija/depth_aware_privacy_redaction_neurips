import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time

# --- Setup Directories ---
output_dir = "realsense_validation_dataset"
depth_dir = os.path.join(output_dir, "depth_data")
rgb_dir = os.path.join(output_dir, "rgb_images")

for d in [depth_dir, rgb_dir]:
    if not os.path.exists(d): os.makedirs(d)

pipeline = rs.pipeline()
config = rs.config()

# USB 3.2 settings
width, height = 1280, 720 
fps = 30 

config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

# Video Writer - Initialize it but don't use it until 'r' is pressed
fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
out_video = cv2.VideoWriter(f'{output_dir}/validation_video.mp4', fourcc, fps, (width, height))

# --- Control Variables ---
recording = False
frame_count = 0
start_time = None

print("Controls: 'r' to START recording | 'q' to STOP and QUIT")

try:
    while True:
        frames = pipeline.wait_for_frames(10000)
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        # Logic for Saving Data
        if recording:
            # First frame of recording: start the clock for FPS calculation
            if start_time is None:
                start_time = time.time()

            # 1. Save Video
            out_video.write(color_image)
            # 2. Save Raw PNG
            cv2.imwrite(os.path.join(rgb_dir, f"frame_{frame_count:05d}.png"), color_image)
            # 3. Save Metric Depth
            np.save(os.path.join(depth_dir, f"depth_{frame_count:05d}.npy"), depth_image)
            
            frame_count += 1

            # Draw a red dot on the display window to show we are recording
            cv2.circle(color_image, (30, 30), 10, (0, 0, 255), -1)
            cv2.putText(color_image, "REC", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Display Windows
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        cv2.imshow('RGB Stream (1280x720)', cv2.resize(color_image, (854, 480)))
        cv2.imshow('Depth Stream (Metric)', cv2.resize(depth_colormap, (854, 480)))

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('r') and not recording:
            recording = True
            print("--- RECORDING STARTED ---")
            
        elif key == ord('q'):
            break

finally:
    if start_time and frame_count > 0:
        total_time = time.time() - start_time
        print(f"\nFinal Stats:")
        print(f"Captured: {frame_count} frames")
        print(f"Duration: {total_time:.2f} seconds")
        print(f"Actual FPS: {frame_count / total_time:.2f}")
    
    out_video.release()
    pipeline.stop()
    cv2.destroyAllWindows()