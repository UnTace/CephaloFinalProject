import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CephDataset

# --- 1. YENİ MİMARİ (ATTENTION U-NET) ---
class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class AttentionUNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=29):
        super(AttentionUNet, self).__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att1 = AttentionBlock(F_g=256, F_l=256, F_int=128)
        self.conv_up1 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att2 = AttentionBlock(F_g=128, F_l=128, F_int=64)
        self.conv_up2 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att3 = AttentionBlock(F_g=64, F_l=64, F_int=32)
        self.conv_up3 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        g1 = self.up1(x4)
        x3_att = self.att1(g=g1, x=x3)
        x = torch.cat([g1, x3_att], dim=1)
        x = self.conv_up1(x)
        
        g2 = self.up2(x)
        x2_att = self.att2(g=g2, x=x2)
        x = torch.cat([g2, x2_att], dim=1)
        x = self.conv_up2(x)
        
        g3 = self.up3(x)
        x1_att = self.att3(g=g3, x=x1)
        x = torch.cat([g3, x1_att], dim=1)
        x = self.conv_up3(x)
        
        return self.outc(x)

# --- 2. HESAPLAMA FONKSİYONLARI ---
MM_PER_PIXEL = 240.0 / 512.0  

def get_coords_from_heatmap(heatmap):
    if heatmap.ndim == 2:
        heatmap = np.expand_dims(heatmap, axis=0)
    elif heatmap.ndim == 3 and heatmap.shape[0] == 1:
        pass 
    else:
        heatmap = heatmap.squeeze(axis=0) if heatmap.shape[0] == 1 else heatmap
        
    coords = []
    for i in range(heatmap.shape[0]):
        hmap = heatmap[i]
        pos = np.argmax(hmap)
        y, x = np.unravel_index(pos, hmap.shape)
        coords.append([x, y])
    return np.array(coords)

def calculate_sdr(model, loader, device, num_classes=29):
    thresholds = [2.0, 2.5, 3.0, 4.0]
    success_counts = {t: 0 for t in thresholds}
    total_landmarks = 0
    
    with torch.no_grad():
        for images, true_heatmaps in tqdm(loader, desc="SDR Hesaplanıyor", leave=False):
            images = images.to(device)
            pred_heatmaps = model(images)
            
            pred_maps_np = pred_heatmaps.cpu().numpy()
            true_maps_np = true_heatmaps.cpu().numpy()
            
            for b in range(images.size(0)):
                pred_coords = get_coords_from_heatmap(pred_maps_np[b])
                true_coords = get_coords_from_heatmap(true_maps_np[b])
                
                num_points_to_compare = min(len(pred_coords), len(true_coords))
                
                for i in range(num_points_to_compare):
                    dist_pixels = np.linalg.norm(pred_coords[i] - true_coords[i])
                    dist_mm = dist_pixels * MM_PER_PIXEL
                    
                    for t in thresholds:
                        if dist_mm <= t:
                            success_counts[t] += 1
                    total_landmarks += 1

    results = {}
    for t in thresholds:
        if total_landmarks > 0:
            results[t] = (success_counts[t] / total_landmarks) * 100
        else:
            results[t] = 0.0
            
    return results, total_landmarks

# --- 3. ANA TEST DÖNGÜSÜ ---
def main():
    current_dir = r"C:\Users\yigitbaran\Desktop\cephProject2"
    modeller_klasoru = os.path.join(current_dir, "modeller")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*60)
    print(f"BİLGİSAYARLI GÖRÜ MODEL TEST SÜRECİ BAŞLATILDI")
    print(f"Kullanılan Donanım Birimi: {device.type.upper()}")
    print("="*60)
    
    if not os.path.exists(modeller_klasoru):
        print(f"HATA: '{modeller_klasoru}' bulunamadı.")
        return
        
    model_dosyalari = [f for f in os.listdir(modeller_klasoru) if f.endswith('.pth')]
    
    if len(model_dosyalari) == 0:
        print(f"HATA: Eğitilmiş model (.pth) bulunamadı.")
        return

    try:
        print("Test veri seti belleğe alınıyor...")
        test_ds = CephDataset(root_dir=current_dir, split="test") 
        test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)
        sample_img, sample_hmap = test_ds[0]
        n_classes = sample_hmap.shape[0]
        print(f"Veri seti başarıyla yüklendi. (Tespit edilecek nokta: {n_classes})\n")
    except Exception as e:
        print("HATA: 'test' klasörü bulunamadı.", e)
        return

    tum_sonuclar = []

    for i, model_adi in enumerate(model_dosyalari, 1):
        print(f"[{i}/{len(model_dosyalari)}] Model Test Ediliyor: {model_adi}")
        model_path = os.path.join(modeller_klasoru, model_adi)
        
        # DİKKAT: Modeli AttentionUNet olarak yüklüyoruz!
        model = AttentionUNet(n_channels=1, n_classes=n_classes).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval() 
        
        sonuclar, test_edilen_nokta = calculate_sdr(model, test_loader, device, n_classes)
        
        tum_sonuclar.append({
            'isim': model_adi,
            'sonuclar': sonuclar,
            'toplam_nokta': test_edilen_nokta
        })
        
        print(f"   -> 2.0mm SDR: %{sonuclar[2.0]:.2f} | 4.0mm SDR: %{sonuclar[4.0]:.2f}\n")

    print("="*60)
    print("                KAPSAMLI MODEL KARŞILAŞTIRMA RAPORU")
    print("="*60)
    for data in tum_sonuclar:
        print(f"Model: {data['isim']} (Toplam Analiz: {data['toplam_nokta']} Nokta)")
        print(f"  - SDR 2.0mm : %{data['sonuclar'][2.0]:.2f} Başarı")
        print(f"  - SDR 2.5mm : %{data['sonuclar'][2.5]:.2f} Başarı")
        print(f"  - SDR 3.0mm : %{data['sonuclar'][3.0]:.2f} Başarı")
        print(f"  - SDR 4.0mm : %{data['sonuclar'][4.0]:.2f} Başarı")
        print("-" * 60)
        
if __name__ == '__main__':
    main()