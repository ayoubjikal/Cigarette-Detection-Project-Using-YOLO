import os
import cv2
from ultralytics import YOLO


IMG = 'IMG_20260102_194751.jpg'
MODEL_PATH = 'runs/detect/train/weights/best.pt'
OUT = 'annotated_calib.jpg'

if not os.path.exists(IMG):
    print(f'Image not found: {IMG}')
    raise SystemExit(1)

model = YOLO(MODEL_PATH)
img = cv2.imread(IMG)

results = model(img, conf=0.2)
r = results[0]

if len(r.boxes) == 0:
    print('No detections. Try a clearer photo, center the cigarette, or increase contrast.')
else:
    print(f'Detections: {len(r.boxes)}')
    for i, box in enumerate(r.boxes):
        xyxy = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = xyxy
        pixel_w = x2 - x1
        conf = float(box.conf[0]) if hasattr(box, 'conf') else None
        cls = int(box.cls[0]) if hasattr(box, 'cls') else None
        print(f"#{i} class={cls} conf={conf:.3f} box={[int(x1),int(y1),int(x2),int(y2)]} pixel_w={pixel_w}")

    try:
        annotated = r.plot()
        cv2.imwrite(OUT, annotated)
        print(f'Annotated image written to {OUT}')
    except Exception as e:
        print('Failed to write annotated image:', e)
