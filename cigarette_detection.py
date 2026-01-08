#!/usr/bin/env python3
"""
Spatial YOLOv8 Detection - Optimisé FPS avec HostNode comme l'exemple officiel
"""
import cv2
import depthai as dai
import numpy as np
import time

MODEL_PATH = "C:/Users/DELL/Desktop/cigarette_detection_yolo/best.rvc2_legacy.rvc2.tar.xz"
FPS = 30

class SpatialVisualizer(dai.node.HostNode):
    """HostNode pour traitement efficace dans le pipeline."""
    
    def __init__(self):
        dai.node.HostNode.__init__(self)
        self.sendProcessingToPipeline(True)
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
    
    def build(self, detections: dai.Node.Output, rgb: dai.Node.Output):
        self.link_args(detections, rgb)
    
    def process(self, detections, rgbPreview):
        frame = rgbPreview.getCvFrame()
        h, w = frame.shape[:2]
        
        # FPS
        self.frame_count += 1
        if time.time() - self.start_time > 1:
            self.fps = self.frame_count / (time.time() - self.start_time)
            self.frame_count = 0
            self.start_time = time.time()
        
        for det in detections.detections:
            x1 = int(det.xmin * w)
            y1 = int(det.ymin * h)
            x2 = int(det.xmax * w)
            y2 = int(det.ymax * h)
            
            z_cm = det.spatialCoordinates.z / 10
            conf = det.confidence * 100
            
            color = (0, 255, 0) if z_cm < 100 else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Cigarette  {conf:.0f}%", (x1, y1 - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(frame, f"Z: {z_cm:.0f}cm", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("OAK-D YOLOv8 Spatial", frame)
        
        if cv2.waitKey(1) == ord('q'):
            self.stopPipeline()


print(f"Modèle: {MODEL_PATH}")
print("Appuyez sur 'q' pour quitter.")

archive = dai.NNArchive(MODEL_PATH)

with dai.Pipeline() as p:
    # Cameras
    camRgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    monoL = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    monoR = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    
    # Stereo (avec extended disparity pour courte distance)
    stereo = p.create(dai.node.StereoDepth)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setExtendedDisparity(True)  # Permet mesure précise < 35cm
    # stereo.setSubpixel(True)  # Désactivé pour plus de FPS
    
    platform = p.getDefaultDevice().getPlatform()
    if platform == dai.Platform.RVC2:
        stereo.setOutputSize(640, 400)
    
    monoL.requestOutput((640, 400)).link(stereo.left)
    monoR.requestOutput((640, 400)).link(stereo.right)
    
    # Spatial Detection Network
    spatialNN = p.create(dai.node.SpatialDetectionNetwork)
    spatialNN.setNNArchive(archive)
    spatialNN.setConfidenceThreshold(0.4)
    spatialNN.input.setBlocking(False)
    spatialNN.setBoundingBoxScaleFactor(0.5)
    spatialNN.setDepthLowerThreshold(100)
    spatialNN.setDepthUpperThreshold(5000)
    
    # Liens
    camRgb.requestOutput((640, 640), dai.ImgFrame.Type.BGR888p).link(spatialNN.input)
    stereo.depth.link(spatialNN.inputDepth)
    
    # HostNode Visualizer (plus efficace que la boucle while)
    visualizer = p.create(SpatialVisualizer)
    visualizer.build(spatialNN.out, spatialNN.passthrough)
    
    # p.run() est plus efficace que start() + while loop
    p.run()

cv2.destroyAllWindows()