import cvzone
from ultralytics import YOLO
import cv2

# مسار الفيديو
cap = cv2.VideoCapture('face/People_Walk.mp4')

# تحميل الموديل
facemodel = YOLO('face\yolov8n-face.pt')

while cap.isOpened():
    rt, frame = cap.read()
    
    if not rt:
        break
    
    frame = cv2.resize(frame, (1020, 720))
    
    face_result = facemodel.predict(frame, conf=0.40)
    
    for info in face_result:
        parameters = info.boxes
        for box in parameters:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            h, w = y2 - y1, x2 - x1
            cvzone.cornerRect(frame, [x1, y1, w, h], l=9, rt=3)
            cv2.putText(frame, 'Face', (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imshow('Face Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()