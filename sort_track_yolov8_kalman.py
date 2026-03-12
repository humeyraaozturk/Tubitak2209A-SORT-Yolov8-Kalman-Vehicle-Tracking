import cv2
import numpy as np
import time
import os
import sys

from ultralytics import YOLO
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity

# --- SORT ---
sys.path.append("./sort")
from sort import Sort

# --- GAZEBO ---
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image as GZImage

# --- GPU BELLEK ---
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)


# -------------------------------------------------
# IOU
# -------------------------------------------------

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2-x1) * max(0, y2-y1)

    box1_area = (box1[2]-box1[0]) * (box1[3]-box1[1])
    box2_area = (box2[2]-box2[0]) * (box2[3]-box2[1])

    union = box1_area + box2_area - inter_area

    if union == 0:
        return 0

    return inter_area / union


# -------------------------------------------------
# KALMAN
# -------------------------------------------------

class KalmanTracker:

    def __init__(self, initial_bbox):

        self.kalman = cv2.KalmanFilter(4,2)

        self.kalman.measurementMatrix = np.array(
            [[1,0,0,0],
             [0,1,0,0]], np.float32)

        self.kalman.transitionMatrix = np.array(
            [[1,0,1,0],
             [0,1,0,1],
             [0,0,1,0],
             [0,0,0,1]], np.float32)

        self.kalman.processNoiseCov = np.eye(4,dtype=np.float32)*0.03

        x1,y1,x2,y2 = initial_bbox

        cx = (x1+x2)/2
        cy = (y1+y2)/2

        self.kalman.statePre = np.array([[cx],[cy],[0],[0]],np.float32)
        self.kalman.statePost = np.array([[cx],[cy],[0],[0]],np.float32)

        self.w = x2-x1
        self.h = y2-y1


    def predict(self):

        pred = self.kalman.predict()

        cx,cy = pred[0],pred[1]

        x1 = int(cx - self.w/2)
        y1 = int(cy - self.h/2)
        x2 = int(cx + self.w/2)
        y2 = int(cy + self.h/2)

        return [x1,y1,x2,y2]


    def correct(self,bbox):

        x1,y1,x2,y2 = bbox

        cx = (x1+x2)/2
        cy = (y1+y2)/2

        self.w = x2-x1
        self.h = y2-y1

        self.kalman.correct(np.array([[np.float32(cx)],[np.float32(cy)]]))


# -------------------------------------------------
# RESNET REID
# -------------------------------------------------

class AracTakipSistemi:

    def __init__(self, hedef_gorsel_yolu):

        print("ResNet hazırlanıyor...")

        base = ResNet50(weights='imagenet', include_top=False, pooling='avg')

        self.extractor = Model(inputs=base.input, outputs=base.output)

        self.hedef_vektor = self.vektor_cikar(hedef_gorsel_yolu)


    def vektor_cikar(self, img):

        if isinstance(img,str):
            img = cv2.imread(img)

        img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        img = cv2.resize(img,(224,224))

        x = image.img_to_array(img)
        x = np.expand_dims(x,axis=0)
        x = preprocess_input(x)

        return self.extractor.predict(x,verbose=0)


    def dogrula(self, frame, bboxlar):

        best_sim = -1
        best_bbox = None

        for bbox in bboxlar:

            x1,y1,x2,y2 = map(int,bbox)

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            try:

                vec = self.vektor_cikar(crop)

                sim = cosine_similarity(self.hedef_vektor,vec)[0][0]

                if sim > best_sim:
                    best_sim = sim
                    best_bbox = bbox

            except:
                continue

        return best_bbox, best_sim


# -------------------------------------------------
# GAZEBO CAMERA
# -------------------------------------------------

class CameraSubscriber:

    def __init__(self, topic):

        self.latest_frame = None

        self.node = Node()
        self.node.subscribe(GZImage, topic, self.cb)


    def cb(self,msg):

        try:

            width = msg.width
            height = msg.height

            img = np.frombuffer(msg.data,dtype=np.uint8)

            frame = img.reshape((height,width,3))

            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            self.latest_frame = frame

        except:
            pass


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():

    TOPIC_NAME = "/world/sonoma/model/iris_with_gimbal/link/downward_camera_link/sensor/downward_camera/image"

    HEDEF_GORSEL = "/home/humeyra/workspace/Tubitak/Tubitak/track_nadir.png"

    MODEL_PATH = "/home/humeyra/workspace/Tubitak/Tubitak/best.pt"


    camera = CameraSubscriber(TOPIC_NAME)

    takip = AracTakipSistemi(HEDEF_GORSEL)

    model = YOLO(MODEL_PATH)


    tracker = Sort(max_age=20, min_hits=1, iou_threshold=0.3)

    checked_tracks = set()


    kalman_tracker = None
    hedef_kilitlendi = False

    frame_counter = 0

    SKIP_FRAMES = 3
    CONF_THRESHOLD = 0.4
    RESNET_SIMILARITY = 0.55

    prev_time = time.time()

    cv2.namedWindow("Gazebo Takip", cv2.WINDOW_NORMAL)

    print("Sistem hazır...")


    while True:

        time.sleep(0.01)

        frame = camera.latest_frame

        if frame is None:
            continue

        frame_counter += 1

        detection_step = frame_counter % SKIP_FRAMES == 0

        detections = []

        if detection_step:

            results = model(frame, conf=CONF_THRESHOLD, device=0, half=True, verbose=False)

            for r in results:

                for box in r.boxes:

                    x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()

                    conf = float(box.conf[0])

                    detections.append([x1,y1,x2,y2,conf])

        if len(detections) == 0:
            detections = np.empty((0,5))
        else:
            detections = np.array(detections)

        tracks = tracker.update(detections.astype(np.float32))


        for track in tracks:

            x1,y1,x2,y2,track_id = track

            x1,y1,x2,y2 = map(int,[x1,y1,x2,y2])

            track_id = int(track_id)

            cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)

            cv2.putText(frame,f"ID {track_id}",(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,0),2)


            if track_id not in checked_tracks:

                best_bbox,score = takip.dogrula(frame, [[x1,y1,x2,y2]])

                checked_tracks.add(track_id)

                if best_bbox is not None and score > RESNET_SIMILARITY:

                    print(f"HEDEF BULUNDU score={score:.2f}")

                    kalman_tracker = KalmanTracker(best_bbox)

                    hedef_kilitlendi = True


        if hedef_kilitlendi and kalman_tracker is not None:

            pred_bbox = kalman_tracker.predict()

            x1,y1,x2,y2 = pred_bbox

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),3)

            cv2.putText(frame,"TAKIP",(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)


        new_time = time.time()

        fps = 1/(new_time-prev_time)

        prev_time = new_time

        cv2.putText(frame,f"FPS:{int(fps)}",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)


        cv2.imshow("Gazebo Takip",frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
