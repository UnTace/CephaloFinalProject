import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
from datetime import datetime

from dataset import CephDataset

# --- MODEL MİMARİSİ (U-Net) ---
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


class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=29):
        super(UNet, self).__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))

        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)

        self.outc = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.conv_up1(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv_up2(x)

        x = self.up3(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv_up3(x)

        return self.outc(x)


def train_model():
    # Cihaz Kontrolü
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*60)
    print("BİLGİSAYARLI GÖRÜ MODEL EĞİTİMİ BAŞLATILIYOR")
    print("="*60)
    print(f"Kullanılan Donanım Birimi: {device.type.upper()}")
    if device.type == 'cuda':
        print(f"Grafik İşlemci (GPU): {torch.cuda.get_device_name(0)}")
    print("="*60)

    # Hiperparametre Optimizasyon Havuzu
    batch_sizes = [4, 8]
    learning_rates = [0.001, 0.0005]
    EPOCHS = 40

    current_dir = r"C:\Users\yigitbaran\Desktop\cephProject2"
    
    # Modellerin ve TXT raporunun kaydedileceği klasörü oluştur
    kayit_klasoru = os.path.join(current_dir, "modeller")
    os.makedirs(kayit_klasoru, exist_ok=True)
    
    # TXT Rapor Dosyasının Yolu
    rapor_dosyasi = os.path.join(kayit_klasoru, "Egitim_Raporu.txt")
    
    # Raporun başına tarih ve donanım bilgisini ekle ("a" modu ile üzerine yazar, eskisini silmez)
    with open(rapor_dosyasi, "a", encoding="utf-8") as f:
        zaman = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n[{zaman}] YENİ HİPERPARAMETRE OPTİMİZASYON OTURUMU BAŞLADI\n")
        f.write(f"Donanım: {device.type.upper()}\n")
        f.write("="*50 + "\n")

    # Dataset Yükleme
    try:
        print("\nEğitim veri seti (Train) belleğe alınıyor...")
        train_ds = CephDataset(root_dir=current_dir, split="train")
        sample_img, sample_hmap = train_ds[0]
        n_classes = sample_hmap.shape[0]
        print(f"Veri seti başarıyla yüklendi. Tespit edilecek anatomik nokta sayısı: {n_classes}")
    except Exception as e:
        print("HATA: Veri seti yüklenemedi. Lütfen 'train' klasör yolunu kontrol ediniz.")
        print(e)
        return

    deney_no = 1
    toplam_deney = len(batch_sizes) * len(learning_rates)

    # --- HİPERPARAMETRE DÖNGÜSÜ (GRID SEARCH) ---
    for bs in batch_sizes:
        for lr in learning_rates:
            print(f"\n>>> DENEY [{deney_no}/{toplam_deney}] | Batch Size: {bs} | Learning Rate: {lr} <<<")
            
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
            
            model = UNet(n_channels=1, n_classes=n_classes).to(device)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)
            
            best_loss = float('inf')
            model_kayit_adi = os.path.join(kayit_klasoru, f"unet_bs{bs}_lr{lr}.pth")

            # --- EĞİTİM DÖNGÜSÜ ---
            for epoch in range(EPOCHS):
                model.train()
                running_loss = 0.0

                loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{EPOCHS}]", leave=True)

                for images, heatmaps in loop:
                    images = images.to(device)
                    heatmaps = heatmaps.to(device)

                    outputs = model(images)
                    loss = criterion(outputs, heatmaps)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    running_loss += loss.item() * images.size(0)
                    loop.set_postfix(anlik_kayip=loss.item())

                epoch_loss = running_loss / len(train_ds)

                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    torch.save(model.state_dict(), model_kayit_adi)
                    loop.set_postfix(ortalama_kayip=epoch_loss, durum="Model Kaydedildi")

            print(f"--- Deney {deney_no} Tamamlandı. En düşük eğitim hatası (MSE): {best_loss:.6f} ---")
            
            # --- TXT DOSYASINA SONUÇLARI YAZDIRMA ---
            with open(rapor_dosyasi, "a", encoding="utf-8") as f:
                f.write(f"Deney No        : {deney_no}/{toplam_deney}\n")
                f.write(f"Model Adı       : unet_bs{bs}_lr{lr}.pth\n")
                f.write(f"Batch Size      : {bs}\n")
                f.write(f"Learning Rate   : {lr}\n")
                f.write(f"Epoch           : {EPOCHS}\n")
                f.write(f"En Düşük MSE    : {best_loss:.6f}\n")
                f.write("-" * 50 + "\n")

            deney_no += 1

    print("\n" + "="*60)
    print("TÜM HİPERPARAMETRE OPTİMİZASYON SÜREÇLERİ BAŞARIYLA TAMAMLANDI.")
    print(f"Modeller ve Raporlar '{kayit_klasoru}' klasörüne kaydedilmiştir.")
    print("="*60)

if __name__ == "__main__":
    train_model()