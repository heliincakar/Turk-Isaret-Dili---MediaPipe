from flask import Flask, render_template, Response
import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model
import time  # Zaman takibi için gerekli kütüphane

app = Flask(__name__)

#model yükleme
DATA_PATH = 'src/MP_Data'

#hareket isimlerini klasörden çek
actions = np.array(sorted([name for name in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, name))]))
print(f"Tespit edilen sınıflar: {actions}")

#modeli yükle
model = load_model('src/en_iyi_model.h5')

#mediaPipe ayarları
mp_holistic = mp.solutions.holistic #vücut, el, yüz noktalarının hepsi
mp_drawing = mp.solutions.drawing_utils #nokta birleştirme

def extract_keypoints(results):
    if results.face_landmarks:
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
    else:
        face = np.zeros(468*3)
        
    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33*4)
    
    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21*3)
        
    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21*3)
        
    return np.concatenate([pose, face, lh, rh])

#kamera-tahmin döngüsü
def generate_frames():
    sequence = [] 
    
    #ekranda sabit olarak bekleniyor yazacak
    current_display_text = "Bekleniyor..." 
    
    #zamanlayıcı başlangıcı
    last_update_time = time.time()
    update_interval = 10  #saniye cinsinden bekleme süresi

    threshold = 0.8 #güven oranı

    cap = cv2.VideoCapture(0)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]
            
            
            #geçen süreyi hesapla
            elapsed_time = time.time() - last_update_time
            remaining_time = int(update_interval - elapsed_time)

            #sadece 10 saniye dolduğunda ve yeterli veri varsa tahmin yap
            if elapsed_time > update_interval and len(sequence) == 30:
                
                #tahmin yap
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                
                # eşiği geçiyorsa yazıyı güncelle
                if res[np.argmax(res)] > threshold: 
                    detected_action = actions[np.argmax(res)]
                    current_display_text = detected_action.upper()
                else:
                    current_display_text = "..." #emin değilse boş geç veya nokta koy
                
                #sayacı sıfırla
                last_update_time = time.time()

            # EKRANA YAZDIRMA
            
            #üst mavi şerit
            cv2.rectangle(image, (0,0), (640, 45), (245, 117, 16), -1)
            
            # kelimeyi ortalayarak yazmak için
            text_size = cv2.getTextSize(current_display_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = (640 - text_size[0]) // 2
            
            cv2.putText(image, current_display_text, (text_x, 33), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # geri sayım göstergesi
            cv2.putText(image, f"Sonraki: {remaining_time}sn", (480, 460), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            
            # web arayüzüne gönder
            ret, buffer = cv2.imencode('.jpg', image)
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n' # internet tarayıcısının anlayacağı .jpg formatına çevirme
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/') #indexe yönlendirme
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed(): #çok parçalı veri akışı olduğu için 
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)