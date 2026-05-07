import cv2 as cv
import mediapipe as mp

img = cv.imread('koi.jpg')

H, W, _ = img.shape

mp_face_detection = mp.solutions.face_detection

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    
    
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    out = face_detection.process(img_rgb)
    
    if out.detections is not None:
        for detection in out.detections:
            location_data = detection.location_data
            bbox = location_data.relative_bounding_box
            
            x1,y1,w,h = bbox.xmin, bbox.ymin, bbox.width, bbox.height

     
            x1 = int(x1 * W)
            y1 =  int(y1 * H)
            w = int(w * W)
            h = int(h * H)

            # img = cv.rectangle(img, (x1,y1), (w + x1, h+ y1), (0,255,0), 10)

            img[y1:y1+h , x1:x1 + w, :] = cv.blur(img[y1:y1+h , x1:x1 + w, :], (30,30))

    cv.imshow('img', img)
    cv.waitKey(0)
