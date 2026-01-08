import cv2
from ultralytics import YOLO

MY_FOCAL_LENGTH = 2524.196044921875   # <--- CHANGE THIS to the number from Step 3
REAL_WIDTH_CM = 8.4

model = YOLO('runs/detect/train/weights/best.pt')
cap = cv2.VideoCapture(0) 

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # Run detection
    results = model(frame, conf=0.5) # conf=0.5 means only show if 50% sure

    for r in results:
        for box in r.boxes:
            # Get pixels
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            pixel_w = x2 - x1
            
            # MATH: Distance (cm) = (Real Width_cm * Focal Length) / Pixel Width
            dist_cm = (REAL_WIDTH_CM * MY_FOCAL_LENGTH) / pixel_w

            # Draw box and distance in cm
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{dist_cm:.1f} cm", (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Cigarette Distance Detector", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): # Press 'q' to stop
        break

cap.release()
cv2.destroyAllWindows()
