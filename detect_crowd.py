import cv2
import numpy as np
from ultralytics import YOLO

# Constants for thresholds
DISTANCE_THRESHOLD = 30  # Pixels for proximity to consider people part of the same group
FPS = 30                # Frames per second

# Initialize YOLOv8 model
model = YOLO('yolov8n.pt')  # Use 'yolov8s.pt' or larger models for better accuracy

# Function to calculate the distance between two bounding box centers
def calculate_distance(box1, box2):
    center1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
    center2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
    return np.linalg.norm(np.array(center1) - np.array(center2))

# Function to detect a crowd based on proximity
def detect_crowd_by_proximity(person_boxes, distance_threshold):
    crowd_boxes = []
    used = [False] * len(person_boxes)  # Track which boxes have been grouped

    for i, box1 in enumerate(person_boxes):
        if used[i]:
            continue
        group = [box1]
        used[i] = True

        for j, box2 in enumerate(person_boxes):
            if i != j and not used[j] and calculate_distance(box1, box2) < distance_threshold:
                group.append(box2)
                used[j] = True

        if len(group) >=2:  # Group is classified as a "crowd" if it has 2 or more people
            x_min = min([b[0] for b in group])
            y_min = min([b[1] for b in group])
            x_max = max([b[2] for b in group])
            y_max = max([b[3] for b in group])
            crowd_boxes.append([x_min, y_min, x_max, y_max])

    return crowd_boxes

# Process the video
video_path = "dataset_video.mp4"
cap = cv2.VideoCapture(video_path)

# Video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output_detected_video.mp4', cv2.VideoWriter_fourcc(*'mp4v'), FPS, (frame_width, frame_height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 on the current frame
    results = model(frame)

    # Extract bounding boxes for "person"
    person_boxes = [
        box.xyxy[0].tolist() for box in results[0].boxes if int(box.cls) == 0  # 0 is the class ID for "person"
    ]

    # Detect crowd based on proximity
    crowd_boxes = detect_crowd_by_proximity(person_boxes, DISTANCE_THRESHOLD)

    # Annotate the frame
    for box in person_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green for "person"
        cv2.putText(frame, "Person", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    for box in crowd_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red for "crowd"
        cv2.putText(frame, "Crowd", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Write annotated frame to the output video
    out.write(frame)

    # Show the frame in a window
    cv2.imshow("Live Detection", frame)

    # Stop the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()  # Close all OpenCV windows
print("Processed video saved as output_detected_video.mp4")
