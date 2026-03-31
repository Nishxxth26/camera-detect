import cv2
import os
import glob

def extract_frames(video_path, output_dir, target_fps=5):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return

    video_fps = int(cap.get(cv2.CAP_PROP_FPS))
    if video_fps == 0:
        video_fps = 30 # Default to 30 if cannot read

    # Calculate skip interval to roughly match target fps
    skip_frames = max(int(video_fps / target_fps), 1)
    
    frame_count = 0
    saved_count = 0
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % skip_frames == 0:
            frame_path = os.path.join(output_dir, f"{video_name}_frame_{saved_count}.jpg")
            
            # Resize image to model resolution directly to save disk space and loading time
            frame = cv2.resize(frame, (224, 224))
            
            cv2.imwrite(frame_path, frame)
            saved_count += 1
            
        frame_count += 1
        
    cap.release()
    print(f"Extracted {saved_count} frames from {video_name} at ~{target_fps} FPS (Original: {video_fps}).")

if __name__ == "__main__":
    # Base directory for the raw video dataset
    input_base_dir = "dataset_videos" 
    
    # Base directory for the extracted frames
    output_base_dir = "dataset_frames"
    
    # Set to 5 FPS to reduce data load and improve analysis speed
    FPS_TARGET = 5 
    
    if not os.path.exists(input_base_dir):
        print(f"Directory {input_base_dir} not found. Creating it...")
        os.makedirs(input_base_dir)
        print("Please place your video files inside class folders (e.g., dataset_videos/normal/ and dataset_videos/tampered/) and run again.")
    else:
        classes = sorted(os.listdir(input_base_dir))
        if not classes:
            print(f"No class folders found in {input_base_dir}. Please add them.")
        
        for class_name in classes:
            class_video_dir = os.path.join(input_base_dir, class_name)
            if not os.path.isdir(class_video_dir): continue
            
            class_output_dir = os.path.join(output_base_dir, class_name)
            video_files = glob.glob(os.path.join(class_video_dir, "*.*"))
            
            print(f"Processing {len(video_files)} videos for class: {class_name}")
            for video_file in video_files:
                extract_frames(video_file, class_output_dir, target_fps=FPS_TARGET)
