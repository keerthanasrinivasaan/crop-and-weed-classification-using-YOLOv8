from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="weedcrop.v1i.yolov5pytorch/data.yaml",
    epochs=30,   # keep small for now
    imgsz=640
)