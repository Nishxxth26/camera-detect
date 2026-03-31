import cv2
import numpy as np
import os

def create_video(filename, is_tampered, num_frames=30, width=224, height=224, fps=5):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    for i in range(num_frames):
        if is_tampered:
            # Tampered: completely black or random static noise
            frame = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
            cv2.putText(frame, "TAMPERED", (20, height//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            # Normal: some moving element
            frame = np.ones((height, width, 3), dtype=np.uint8) * 200
            # Draw a moving circle
            cv2.circle(frame, ( (i * 10) % width, height // 2), 20, (0, 255, 0), -1)
            cv2.putText(frame, "NORMAL", (20, height//2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        out.write(frame)
        
    out.release()
    print(f"Created {filename}")

def main():
    base_dir = "dataset_videos"
    classes = ["normal", "tampered"]
    
    for c in classes:
        os.makedirs(os.path.join(base_dir, c), exist_ok=True)
        
    # Generate 3 videos for each class
    for i in range(3):
        create_video(os.path.join(base_dir, "normal", f"normal_video_{i}.mp4"), is_tampered=False)
        create_video(os.path.join(base_dir, "tampered", f"tampered_video_{i}.mp4"), is_tampered=True)

if __name__ == "__main__":
    main()
