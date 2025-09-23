      
                

# from ultralytics import YOLO
# import random

# # Load your model
# model = YOLO("yolov8m.pt")  # Replace with your custom model if needed

# # Train the model
# results = model.train(
#     data="/mnt/additional-disk/boxmot/handwash--2/data.yaml",
#     epochs=80,
#     patience=15,
#     pretrained=True,
#     imgsz=640,
#     batch=8,
#     optimizer='AdamW',
#     cache='disk',
#     amp=True,
#     device="cuda:0",
#     val=True,
#     project="handwash deduction1",
#     name="handwash deduction1",
#     exist_ok=True,
#     hsv_h=0.015,    
#     shear=2,     # HSV hue augmentation
#     hsv_s=0.7,           # HSV saturation
#     hsv_v=0.4, 
#     # Learning rate and warmup
#     lr0=0.001,
#     warmup_epochs=3,

#     verbose=True,
#     save_period=10,
#     workers=4
# )

# from ultralytics import YOLO 

# model=YOLO("/mnt/additional-disk/boxmot/src2/fire-and-smoke/fire-and-smoke/weights/best.pt")
# model.predict("/mnt/additional-disk/boxmot/inputs/OIP.jpg",save=True,conf=0.25)
