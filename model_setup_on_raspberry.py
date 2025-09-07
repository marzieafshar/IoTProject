from flask import Flask, Response
import cv2
import numpy as np
from ultralytics import YOLO
import time

app = Flask(__name__)

# --------------------------
# Load YOLO model
# --------------------------
# اینجا مسیر مدل خودت رو بذار
# مثلا: model = YOLO("runs/detect/train/weights/best.pt")
model = YOLO("yolov8n.pt")   # مدل آماده YOLOv8n
labels = model.names

# --------------------------
# Video source: animals.mp4
# --------------------------
cap = cv2.VideoCapture("animals.mp4")

def gen_frames():
    bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133),
                   (88,159,106), (96,202,231), (159,124,168), (169,162,241),
                   (98,118,150), (172,176,184)]
    frame_rate_buffer = []
    fps_avg_len = 50
    avg_frame_rate = 0

    while True:
        t_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break  # پایان ویدیو

        # YOLO inference
        results = model(frame, verbose=False)
        detections = results[0].boxes
        object_count = 0

        for det in detections:
            xyxy = det.xyxy.cpu().numpy().squeeze().astype(int)
            xmin, ymin, xmax, ymax = xyxy
            classidx = int(det.cls.item())
            classname = labels[classidx]
            conf = det.conf.item()

            if conf > 0.5:
                color = bbox_colors[classidx % len(bbox_colors)]
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
                label = f'{classname}: {int(conf*100)}%'
                label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_ymin = max(ymin, label_size[1] + 10)
                cv2.rectangle(frame, (xmin, label_ymin-label_size[1]-10),
                              (xmin+label_size[0], label_ymin+base_line-10), color, cv2.FILLED)
                cv2.putText(frame, label, (xmin, label_ymin-7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
                object_count += 1

        # نوشتن FPS و تعداد اشیا روی فریم
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (10,20),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)
        cv2.putText(frame, f'Objects: {object_count}', (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # FPS محاسبه
        t_stop = time.perf_counter()
        frame_rate_calc = 1 / (t_stop - t_start)
        if len(frame_rate_buffer) >= fps_avg_len:
            frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)
        avg_frame_rate = np.mean(frame_rate_buffer)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # روی IP سیستم در پورت 5000 استریم میشه
    # مثال: http://192.168.1.10:5000/video_feed
    app.run(host="0.0.0.0", port=5000, debug=False)
