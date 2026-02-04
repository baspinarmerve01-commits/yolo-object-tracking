from ultralytics import YOLO
import csv

model = YOLO("runs/detect/train6/weights/best.pt")

results = model.track(
    source=0,
    tracker="botsort.yaml",
    persist=True,
    stream=True
)

with open("tracks.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "class", "id", "x1", "y1", "x2", "y2"])

    frame_id = 0
    for r in results:
        frame_id += 1
        if r.boxes is None or r.boxes.id is None:
            continue

        for box, cls, tid in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.id):
            x1, y1, x2, y2 = box.tolist()
            writer.writerow([frame_id, int(cls), int(tid), x1, y1, x2, y2])
            print(frame_id, int(cls), int(tid), x1, y1, x2, y2)
