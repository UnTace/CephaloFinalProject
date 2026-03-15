import torch
print("CUDA Erişilebilir mi?:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Ekran Kartı:", torch.cuda.get_device_name(0))
else:
    print("Hala CPU görünüyor :(")