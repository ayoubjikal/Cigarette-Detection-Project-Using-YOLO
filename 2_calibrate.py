import cv2
from ultralytics import YOLO


REAL_WIDTH_CM = 8.4
DISTANCE_TO_CAM_CM = 170.0
# ----------------

model = YOLO('runs/detect/train/weights/best.pt')
img = cv2.imread('IMG_20260102_194751.jpg')
results = model(img, conf=0.2)

if len(results[0].boxes) > 0:
    # Get the width of the box in pixels
    box = results[0].boxes[0].xyxy[0].cpu().numpy()
    x1, y1, x2, y2 = box
    pixel_width = x2 - x1
    
    # MATH: Focal Length = (Pixels * Distance_cm) / Real Width_cm
    focal_length = (pixel_width * DISTANCE_TO_CAM_CM) / REAL_WIDTH_CM

    print("--- CALIBRATION SUCCESS ---")
    print(f"Pixel Width: {pixel_width}")
    print(f"YOUR FOCAL LENGTH: {focal_length}")
    print("Copy the Focal Length number for the next script (use in 3_distance_cam.py)!")
else:
    print("Model didn't see the cigarette. Make sure the photo is clear.")
