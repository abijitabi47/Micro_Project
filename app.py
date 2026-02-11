from flask import Flask, render_template, request, Response
import os
import cv2
from ultralytics import YOLO

# Silence YOLO logs
os.environ["YOLO_VERBOSE"] = "False"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["OUTPUT_FOLDER"] = "static"

# Load model on GPU
model = YOLO("yolov8l.pt").to("cuda")

camera = cv2.VideoCapture(0)

# -----------------------------
# Detect traffic light color
# -----------------------------
def detect_traffic_light_color(img):
    if img is None or img.size == 0:
        return "UNKNOWN"

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0,120,70), (10,255,255))
    red2 = cv2.inRange(hsv, (170,120,70), (180,255,255))
    red = red1 + red2
    yellow = cv2.inRange(hsv, (15,120,120), (35,255,255))
    green = cv2.inRange(hsv, (40,70,70), (90,255,255))

    if cv2.countNonZero(red) > 500:
        return "RED"
    elif cv2.countNonZero(yellow) > 500:
        return "YELLOW"
    elif cv2.countNonZero(green) > 500:
        return "GREEN"
    return "UNKNOWN"

# -----------------------------
# Process uploaded video (FIXED)
# -----------------------------
def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 25

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (width, height)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (width, height))
        traffic_status = None

        results = model(frame, verbose=False)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                name = model.names[cls]
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                roi = frame[y1:y2, x1:x2]
                label = name

                if name == "traffic light":
                    traffic_status = detect_traffic_light_color(roi)
                    label = f"{traffic_status} - TRAFFIC LIGHT"

                elif name == "stop sign":
                    label = "STOP SIGN"

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        if traffic_status:
            colors = {"RED":(0,0,255), "YELLOW":(0,255,255), "GREEN":(0,255,0)}
            cv2.putText(frame, f"Traffic Signal: {traffic_status}",
                        (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        colors[traffic_status], 3)

        out.write(frame)

    cap.release()
    out.release()

# -----------------------------
# Image / Video Upload
# -----------------------------
@app.route("/", methods=["GET","POST"])
def index():
    result_text = ""
    output_image = None
    output_video = None
    traffic_light_status = None

    if request.method == "POST":
        file = request.files["file"]
        filename = file.filename
        input_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(input_path)

        if filename.lower().endswith((".jpg",".jpeg",".png")):
            img = cv2.imread(input_path)
            results = model(img, verbose=False)

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    name = model.names[cls]
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    roi = img[y1:y2, x1:x2]
                    label = name

                    if name == "traffic light":
                        traffic_light_status = detect_traffic_light_color(roi)
                        label = f"Traffic Light - {traffic_light_status}"

                    elif name == "stop sign":
                        label = "STOP SIGN"

                    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(img, label, (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                    result_text += label + "\n"

            output_image = "result.jpg"
            cv2.imwrite(os.path.join("static", output_image), img)

        elif filename.lower().endswith((".mp4",".avi",".mov")):
            output_video = "result_video.avi"
            process_video(input_path, os.path.join("static", output_video))

    return render_template(
        "index.html",
        result=result_text,
        image=output_image,
        video=output_video,
        traffic_light=traffic_light_status
    )

# -----------------------------
# Live View
# -----------------------------
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        results = model(frame, verbose=False)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                name = model.names[cls]
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, name, (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

@app.route("/live")
def live():
    return """
    <h2 style="text-align:center;">🚦 Live Traffic Detection</h2>
    <div style="text-align:center;">
        <img src="/video_feed">
        <br><br>
        <a href="/">← Back</a>
    </div>
    """

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("static", exist_ok=True)
    app.run(debug=False)
