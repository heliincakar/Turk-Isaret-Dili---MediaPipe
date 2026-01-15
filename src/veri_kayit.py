import cv2
import numpy as np
import os
import mediapipe as mp

#oluşturulacak veriseti yolu
DATA_PATH = os.path.join('MP_Data') 
#veriseti etiketleri
actions = np.array(['merhaba', 'nasilsin', 'iyiyim', 'tesekkurler', 
                    'lutfen', 'yardim_et', 'evet', 'hayir', 
                    'tamam', 'kendine_iyi_bak'])

no_sequences = 60   #hedeflediğimiz toplam video sayısı
start_folder = 30   #kaçıncı videodan başlasın? (0-29 arası dolu, 30'dan başla diyoruz)
sequence_length = 30 #her video 30 kare

for action in actions: 
    #range(30, 60) yapıyoruz ki sadece yeni klasörleri oluştursun
    for sequence in range(start_folder, no_sequences):
        os.makedirs(os.path.join(DATA_PATH, action, str(sequence))) #her bir klasör için 30 tane .npy içeren klasör oluşturur

#mediapipe bŞLngıç
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

#vücut noktalarını çıkarmak için;
def extract_keypoints(results):
    if results.face_landmarks:
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() #LSTM (sıralı yazmak için) flatten
    else:
        face = np.zeros(468*3) #yüzde 468 nokta var her x y z için çarpıyoru
        
    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33*4) #vücut için x y z ve görünürlük ile çarpma(kadraj dışı veri, sistem çökmesin diye)
    
    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21*3)
        
    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21*3)
        
    return np.concatenate([pose, face, lh, rh]) #tüm parçaları birleştiriyor

#video başlatma
cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    
    #her hareket için döngü
    for action in actions:
        
        # her video için döngü
        for sequence in range(start_folder, no_sequences):
            
            #bekleme
            while True:
                ret, frame = cap.read()
                if not ret: break
                #okunan kamera görüntüsünün gerekli dönüşümleri yapılır
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = holistic.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                #kamera görüntüsündeki sol el sağ el ve pose noktalarını birleştiren çizgileri oluşturma
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                
                cv2.putText(image, '"BOSLUK" (SPACE) TUSUNA BAS', (50,50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255, 0), 2, cv2.LINE_AA)
                #video numarasını gösteriyoruz
                cv2.putText(image, 'Su anki Hareket: {} | Video No: {}'.format(action, sequence), (50,90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA)

                cv2.imshow('Veri Toplayici', image)

                key = cv2.waitKey(10)
                #boşluk tuşuna basılınca bekleme modundan çık
                if key & 0xFF == ord(' '): 
                    break 
                #q tuşu ile programı sonlandırma
                if key & 0xFF == ord('q'): 
                    cap.release()
                    cv2.destroyAllWindows()
                    exit() 

            #kayıt alma
            for frame_num in range(sequence_length):
                ret, frame = cap.read()
                if not ret: break

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = holistic.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                
                cv2.putText(image, 'KAYDEDILIYOR... ({}/{})'.format(frame_num+1, sequence_length), (120,200), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0, 255), 4, cv2.LINE_AA)
                
                keypoints = extract_keypoints(results) #noktaları fonksiyon ile sayı dizisine çevirme
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num)) #kaydetme yeri
                np.save(npy_path, keypoints) #kaydetme

                cv2.imshow('Veri Toplayici', image)
                cv2.waitKey(1) 

    cap.release()
    cv2.destroyAllWindows() #program bitişi