import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard, ModelCheckpoint

DATA_PATH = 'MP_Data' 
SEQUENCE_LENGTH = 30 #her videodaki kare sayısı (npy dosya sayısı)

#klasördeki hareket isimlerini otomatik al
try:
    actions = np.array([name for name in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, name))])
    print(f"Tespit edilen hareketler: {actions}")
except FileNotFoundError:
    print("HATA: 'MP_Data' klasörü bulunamadı. Lütfen dizini kontrol et.")
    exit()

#veri işleme

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

print("\nVeriler yükleniyor...")

for action in actions:
    #ilgili hareketin klasör yolunu bul (Örn: MP_Data/evet)
    action_path = os.path.join(DATA_PATH, action)
    
    #o klasördeki tüm video klasörlerini listele (0, 1, 2...)
    # sıralı vermezse diye sorted ile sıralıyoruz
    video_folders = sorted([f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))], key=lambda x: int(x))
    
    print(f"'{action}' için {len(video_folders)} adet video yükleniyor...")
    
    for sequence in video_folders:
        window = []
        try:
            # 0.npy'den 29.npy'ye kadar oku
            for frame_num in range(SEQUENCE_LENGTH):
                res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
                window.append(res)
            
            sequences.append(window)
            labels.append(label_map[action])
        except Exception as e:
            #eksik kare veya bozuk dosya varsa o videoyu atla
            print(f"Uyarı: {action}/{sequence} videosunda hata oluştu, atlanıyor.")
            pass

print(f"\nVeri Yükleme Tamamlandı. Toplam Eğitim Verisi Sayısı: {len(sequences)}")

#veri yoksa işlemi durdur
if len(sequences) == 0:
    print("HATA: Hiçbir .npy dosyası yüklenemedi. Klasör yollarını kontrol et.")
    exit()

#verileri numpy dizisine çevirme
X = np.array(sequences)
y = to_categorical(labels).astype(int)

#veriyi Eğitim ve Test olarak ayırma (%5 test, %95 eğitim)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)

#LSTM MODEL

model = Sequential()

# Modelin yapısı
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(SEQUENCE_LENGTH, 1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))

model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# Çıktı katmanı dinamik olarak hareket sayısına göre ayarlanır
model.add(Dense(actions.shape[0], activation='softmax'))

# Modeli Derleme
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

model.summary()

# EĞİTİM
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

checkpoint = ModelCheckpoint('en_iyi_model.h5', 
                             monitor='categorical_accuracy', 
                             verbose=1, 
                             save_best_only=True, 
                             mode='max')

print("\n--- Eğitim Başlıyor ---")
model.fit(X_train, y_train, epochs=150, callbacks=[tb_callback, checkpoint])

model.save('son_model.h5')
print("\nİşlem Tamam! Modeller kaydedildi.")