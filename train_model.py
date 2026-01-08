import zipfile
import os
from ultralytics import YOLO

# 1. Unzip the dataset
zip_file = "dataset.zip" # The name of your downloaded zip
extract_folder = "cigarette_data" # Folder name where it will be unzipped

if not os.path.exists(extract_folder):
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)
    print(f"Extracted dataset to {extract_folder}")

# 2. Find the data.yaml file
# Roboflow usually puts data.yaml in the root of the unzipped folder
data_yaml_path = os.path.abspath(f"{extract_folder}/data.yaml")

# 3. Load and Train
model = YOLO('yolov8n.pt') 

# Train using the local path
model.train(
    data=data_yaml_path, 
    epochs=50, 
    imgsz=640
)