import os
import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import random # Veri artırma için eklendi

class CephDataset(Dataset):
    # DİKKAT: sigma=5 yerine sigma=3 yaptık, model daha keskin nişan alacak!
    def __init__(self, root_dir, split="train", target_size=(512, 512), sigma=3, num_landmarks=29):
        self.target_size = target_size
        self.sigma = sigma
        self.num_landmarks = num_landmarks
        self.split = split # Modu kaydettik (Train mi Test mi bilmemiz lazım)

        possible_paths = [
            os.path.join(root_dir, split),
            os.path.join(root_dir, "Aariz", split),
            root_dir  
        ]

        self.base_path = None
        for path in possible_paths:
            if os.path.exists(os.path.join(path, "Cephalograms")):
                self.base_path = path
                break

        if self.base_path is None:
            if os.path.exists(os.path.join(root_dir, "Cephalograms")):
                self.base_path = root_dir
            else:
                raise FileNotFoundError(
                    f"'{split}' veri klasörü bulunamadı! Lütfen 'cephProject2/{split}' yapısını kontrol et.")

        self.img_dir = os.path.join(self.base_path, "Cephalograms")
        self.json_dir = os.path.join(self.base_path, "Annotations", "Cephalometric Landmarks", "Senior Orthodontists")

        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Resim klasörü bulunamadı: {self.img_dir}")

        self.image_files = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        print(f"[{split.upper()}] Modu Başlatıldı. {len(self.image_files)} adet resim bulundu.")

    def __len__(self):
        return len(self.image_files)

    def generate_heatmap(self, landmarks, height, width):
        heatmaps = np.zeros((self.num_landmarks, height, width), dtype=np.float32)

        for i, (x, y) in enumerate(landmarks):
            if i >= self.num_landmarks:
                break 
            if x < 0 or y < 0 or x >= width or y >= height:
                continue

            xx, yy = np.meshgrid(np.arange(width), np.arange(height))
            dist = (xx - x) ** 2 + (yy - y) ** 2
            heatmaps[i] = np.exp(-dist / (2 * self.sigma ** 2))

        return heatmaps

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        json_name = os.path.splitext(img_name)[0] + ".json"

        img_path = os.path.join(self.img_dir, img_name)
        json_path = os.path.join(self.json_dir, json_name)

        # 1. Resmi Oku
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Resim okunamadı: {img_path}")

        orig_h, orig_w = image.shape

        # 2. JSON Oku
        landmarks = []
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)

            def extract_points(obj):
                if isinstance(obj, dict):
                    if 'x' in obj and 'y' in obj:
                        landmarks.append([obj['x'], obj['y']])
                    else:
                        for v in obj.values():
                            extract_points(v)
                elif isinstance(obj, list):
                    for item in obj:
                        extract_points(item)

            extract_points(data)
        else:
            print(f"UYARI: JSON bulunamadı -> {json_name}")

        landmarks = np.array(landmarks)

        # 3. Resize (Boyutlandırma)
        image_resized = cv2.resize(image, self.target_size)
        scale_x = self.target_size[0] / orig_w
        scale_y = self.target_size[1] / orig_h

        if len(landmarks) > 0:
            landmarks_resized = landmarks * [scale_x, scale_y]
        else:
            landmarks_resized = np.zeros((0, 2))

        # ==========================================================
        # 4. DATA AUGMENTATION (VERİ ARTIRMA) BLOĞU
        # Sadece 'train' modundaysa kafaları rastgele döndür ve kaydır!
        # ==========================================================
        if self.split == "train" and len(landmarks_resized) > 0:
            # Rastgele -15 ile +15 derece arası dönme
            angle = random.uniform(-15, 15)
            # Rastgele X ve Y ekseninde -20 ile +20 piksel arası kayma
            tx = random.uniform(-20, 20)
            ty = random.uniform(-20, 20)
            # Rastgele %90 ile %110 arası yakınlaştırma/uzaklaştırma
            scale = random.uniform(0.9, 1.1)

            # OpenCV Dönüşüm Matrisi (Matematiksel Merkezleme)
            center = (self.target_size[0] / 2, self.target_size[1] / 2)
            M = cv2.getRotationMatrix2D(center, angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty

            # Resmi Geometrik Olarak Çevir
            image_resized = cv2.warpAffine(image_resized, M, self.target_size, 
                                           flags=cv2.INTER_LINEAR, 
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            # İşaretli Noktaları (Landmarkları) da Birebir Aynı Oranda Çevir
            ones = np.ones(shape=(len(landmarks_resized), 1))
            points_ones = np.hstack([landmarks_resized, ones])
            landmarks_resized = M.dot(points_ones.T).T
        # ==========================================================

        # 5. Heatmap Oluştur
        heatmaps = self.generate_heatmap(landmarks_resized, self.target_size[1], self.target_size[0])

        # 6. Tensor Yap
        image_tensor = torch.from_numpy(image_resized).float().unsqueeze(0) / 255.0
        heatmap_tensor = torch.from_numpy(heatmaps).float()

        return image_tensor, heatmap_tensor

# --- TEST KISMI ---
# --- TEST KISMI ---
if __name__ == "__main__":
    current_folder = r"C:\Users\yigitbaran\Desktop\cephProject2"
    print(f"Çalışılan Dizin: {current_folder}")

    try:
        ds = CephDataset(root_dir=current_folder, split="train")

        # İlk veriyi çek (Her çalıştırdığında resmin açısı ve yeri hafif değişecek!)
        img, hmap = ds[0]

        print(f"\n--- BAŞARILI ---")
        print(f"Giriş Resmi: {img.shape}")
        print(f"Çıkış Heatmap: {hmap.shape}")

        if hmap.shape[0] == 0:
            print("!!! HATA: Hala 0 landmark görünüyor. JSON yapısı çok farklı olabilir.")
        else:
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(img.squeeze(), cmap='gray')
            plt.title("X-Ray (Artırılmış)")

            plt.subplot(1, 2, 2)
            combined = torch.max(hmap, dim=0)[0]
            plt.imshow(combined, cmap='jet')
            plt.title(f"Heatmap ({hmap.shape[0]} Nokta)")

            plt.show()

    except Exception as e:
        print("\nHATA ALINDI:")
        print(e)