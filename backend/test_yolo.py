from ultralytics import YOLO 

model = YOLO("yolov8n.pt")

results = model("traffic.jpg")

counts = {"car":0, "bus":0, "truck":0, "motorcycle":0}

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]

        if label in counts:    # If detected object is in your dictionary: Increase count
            counts[label] += 1

print(counts)

import cv2 # used for Image display.

annotated = results[0].plot()
cv2.imshow("Detection", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
