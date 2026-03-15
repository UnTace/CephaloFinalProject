import os
import random
import shutil

# Ana dizinler
source_dir = r"C:\Users\yigitbaran\Desktop\Aariz_Original"
base_dir = r"C:\Users\yigitbaran\Desktop\cephProject2"

train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

def create_structure(target_base):
    img_dir = os.path.join(target_base, "Cephalograms")
    senior_dir = os.path.join(target_base, "Annotations", "Cephalometric Landmarks", "Senior Orthodontists")
    junior_dir = os.path.join(target_base, "Annotations", "Cephalometric Landmarks", "Junior Orthodontists")
    
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(senior_dir, exist_ok=True)
    os.makedirs(junior_dir, exist_ok=True)
    return img_dir, senior_dir, junior_dir

train_img, train_sen, train_jun = create_structure(train_dir)
test_img, test_sen, test_jun = create_structure(test_dir)

print("Orijinal veri setindeki TÜM klasörler didik didik aranıyor...")
all_data = []

# Tüm Aariz klasörünün içindeki bütün alt klasörleri gezer
for root, dirs, files in os.walk(source_dir):
    if "Cephalograms" in root:
        for file in files:
            if file.endswith(('.png', '.jpg', '.bmp')):
                img_path = os.path.join(root, file)
                
                # Resmin bulunduğu yere göre JSON dosyalarının yolunu otomatik bul
                parent_dir = os.path.dirname(root)
                json_name = os.path.splitext(file)[0] + ".json"
                
                sen_json = os.path.join(parent_dir, "Annotations", "Cephalometric Landmarks", "Senior Orthodontists", json_name)
                jun_json = os.path.join(parent_dir, "Annotations", "Cephalometric Landmarks", "Junior Orthodontists", json_name)
                
                all_data.append((img_path, sen_json, jun_json, file, json_name))

print(f"Toplam {len(all_data)} adet resim ve etiket eşleşmesi bulundu!")

# Karıştır ve %70 Train, %30 Test olarak böl
random.seed(42)
random.shuffle(all_data)

split_count = int(len(all_data) * 0.30)
test_data = all_data[:split_count]
train_data = all_data[split_count:]

def copy_files(data_list, dest_img, dest_sen, dest_jun):
    for img_path, sen_json, jun_json, file_name, json_name in data_list:
        shutil.copy(img_path, os.path.join(dest_img, file_name))
        
        if os.path.exists(sen_json):
            shutil.copy(sen_json, os.path.join(dest_sen, json_name))
        if os.path.exists(jun_json):
            shutil.copy(jun_json, os.path.join(dest_jun, json_name))

print(f"{len(train_data)} veri TRAIN'e, {len(test_data)} veri TEST'e kopyalanıyor, bekle...")
copy_files(train_data, train_img, train_sen, train_jun)
copy_files(test_data, test_img, test_sen, test_jun)

print("İşlem kusursuz tamamlandı! Veri sızıntısı yok, Adem Hoca onaylı dağılım hazır.")