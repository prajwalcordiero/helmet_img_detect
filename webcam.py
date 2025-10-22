import cv2
from ultralytics import YOLO

# Load your trained model
model = YOLO('Weights/best.pt')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame)

    # Get detections from results
    detections = results[0]

    # Initialize message
    message = "No helmet detected"

    # Check detections if any
    if detections.boxes is not None and len(detections.boxes) > 0:
        # Each detection has a class: 0 or 1 usually
        # Get the class of the highest confidence detection
        detected_classes = detections.boxes.cls.cpu().numpy()

        # Assuming 0 = With Helmet, 1 = Without Helmet (adjust if needed)
        if 0 in detected_classes:
            message = "Helmet detected ✅"
        elif 1 in detected_classes:
            message = "No helmet detected ❌"

    # Draw detection results on frame
    annotated_frame = results[0].plot()

    # Put text message on frame
    cv2.putText(annotated_frame, message, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if "Helmet" in message else (0, 0, 255), 2)

    cv2.imshow("Helmet Detection", annotated_frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
