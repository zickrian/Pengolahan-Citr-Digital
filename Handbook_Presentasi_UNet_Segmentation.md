# 📘 HANDBOOK PRESENTASI
## Eksperimen Segmentasi Citra: U-Net vs U-Net++ untuk Flood Area Segmentation

---

# 🎯 OVERVIEW EKSPERIMEN

## Tujuan Eksperimen
Membandingkan performa dua arsitektur deep learning untuk **semantic segmentation**:
1. **U-Net** dengan pretrained encoder (ResNet34)
2. **U-Net++** dengan pretrained encoder (ResNet34)

## Dataset
- **Nama:** Flood Area Segmentation
- **Sumber:** Kaggle (`faizalkarim/flood-area-segmentation`)
- **Total Data:** ~290 gambar
- **Jenis Task:** Binary Segmentation (Area Banjir vs Background)

## Hasil Akhir yang Diharapkan
- Model terlatih yang dapat melakukan segmentasi area banjir
- Perbandingan performa U-Net vs U-Net++
- Visualisasi hasil prediksi
- Analisis kasus berhasil dan gagal

---

# 📑 DAFTAR ISI

| Part | Judul | Halaman |
|------|-------|---------|
| 1 | Import Packages/Library | 3 |
| 2 | Data Preparation | 5 |
| 3 | Data Augmentation & DataLoaders | 8 |
| 4 | Model Architecture | 11 |
| 5 | Loss Function & Metrics | 14 |
| 6 | Training Functions | 17 |
| 7 | Training Models | 19 |
| 8 | Training History Visualization | 21 |
| 9 | Evaluasi Test Set | 23 |
| 10 | Visualisasi Hasil Segmentasi | 25 |
| 11 | Analisis Kasus Berhasil & Gagal | 27 |
| 12 | Tabel Perbandingan & Export | 29 |

---

# 📌 PART 1: Import Semua Packages/Library yang Digunakan

## 🎯 Tujuan
Mengimpor semua library yang diperlukan untuk eksperimen dan mengkonfigurasi environment.

## 📦 Library yang Digunakan

| Library | Fungsi | Penjelasan |
|---------|--------|------------|
| `torch` | Deep Learning Framework | Framework utama untuk training neural network |
| `torchvision` | Computer Vision | Utilities untuk image processing |
| `segmentation_models_pytorch` | Model Segmentasi | Library berisi arsitektur U-Net, U-Net++, dll |
| `albumentations` | Data Augmentation | Augmentasi gambar yang cepat dan fleksibel |
| `opencv (cv2)` | Image I/O | Membaca dan menulis file gambar |
| `numpy` | Numerical Computing | Operasi array dan matriks |
| `matplotlib` | Visualization | Membuat grafik dan plot |
| `sklearn` | Machine Learning Utils | Train-test split |
| `kagglehub` | Dataset Download | Download dataset dari Kaggle |

## 💻 Kode Penting

```python
# Set device - otomatis pilih GPU jika tersedia
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Set random seed untuk reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
```

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Kita menggunakan **PyTorch** sebagai deep learning framework karena fleksibilitasnya"
> 2. "Library `segmentation_models_pytorch` menyediakan arsitektur segmentasi siap pakai dengan pretrained encoder"
> 3. "Random seed = 42 memastikan eksperimen **reproducible** (hasil sama jika dijalankan ulang)"
> 4. "GPU (CUDA) akan mempercepat training hingga 10-50x dibanding CPU"

## ✅ Output yang Diharapkan
```
Using device: cuda
✓ All libraries imported successfully!
```

---

# 📌 PART 2: Data Preparation (Download Dataset dari Kaggle)

## 🎯 Tujuan
1. Download dataset Flood Area Segmentation dari Kaggle
2. Eksplorasi struktur folder dataset
3. Load path gambar dan mask
4. Split data menjadi Train/Validation/Test

## 📊 Struktur Dataset

```
flood-area-segmentation/
├── Image/           ← Gambar RGB asli (satellite/aerial)
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
└── Mask/            ← Binary mask (ground truth)
    ├── img_001.png
    ├── img_002.png
    └── ...
```

## 🔢 Pembagian Data

| Split | Persentase | Jumlah (~) | Fungsi |
|-------|------------|------------|--------|
| **Training** | 70% | ~203 | Melatih model |
| **Validation** | 15% | ~43 | Tuning hyperparameter |
| **Test** | 15% | ~44 | Evaluasi final |

## 💻 Kode Penting

```python
# Download dataset menggunakan kagglehub
dataset_path = kagglehub.dataset_download("faizalkarim/flood-area-segmentation")

# Split data dengan stratified random
train_images, temp_images, train_masks, temp_masks = train_test_split(
    image_paths, mask_paths, test_size=0.3, random_state=42
)
```

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Dataset berisi gambar **satellite/aerial** dari area banjir"
> 2. "Setiap gambar memiliki **mask** yang menandai area banjir (putih) dan background (hitam)"
> 3. "Kita split 70-15-15 agar model tidak 'menghafal' data training (overfitting)"
> 4. "Test set **tidak pernah dilihat** model selama training - untuk evaluasi yang fair"

## 🖼️ Visualisasi Sample

```
┌─────────────────┐  ┌─────────────────┐
│   Original      │  │   Ground Truth  │
│   Image         │  │   Mask          │
│  (RGB Color)    │  │  (Binary B/W)   │
└─────────────────┘  └─────────────────┘
```

## ✅ Output yang Diharapkan
```
✓ Total images: 290
✓ Total masks: 290
Train: 203 images (70.0%)
Validation: 43 images (15.0%)
Test: 44 images (15.0%)
```

---

# 📌 PART 3: Data Augmentation dan DataLoaders

## 🎯 Tujuan
1. Mendefinisikan transformasi/augmentasi data
2. Membuat Dataset class untuk PyTorch
3. Membuat DataLoader untuk batch processing

## 🔧 Hyperparameters

| Parameter | Nilai | Penjelasan |
|-----------|-------|------------|
| `IMG_SIZE` | 256 × 256 | Ukuran input gambar |
| `BATCH_SIZE` | 8 | Jumlah gambar per batch |
| `NUM_EPOCHS` | 20 | Jumlah iterasi training |
| `LEARNING_RATE` | 1e-4 | Kecepatan pembelajaran |

## 🔄 Data Augmentation

### Apa itu Data Augmentation?
> Data augmentation adalah teknik untuk **memperbanyak data training secara artifisial** dengan melakukan transformasi pada gambar asli.

### Augmentasi yang Digunakan

| Augmentasi | Probabilitas | Penjelasan Visual |
|------------|--------------|-------------------|
| `HorizontalFlip` | 50% | `[→]` ↔ `[←]` Flip horizontal |
| `VerticalFlip` | 50% | `[↑]` ↔ `[↓]` Flip vertikal |
| `RandomRotate90` | 50% | Rotasi 90°, 180°, 270° |
| `ShiftScaleRotate` | 50% | Geser, zoom, rotasi kecil |
| `RandomBrightnessContrast` | 50% | Ubah kecerahan & kontras |
| `GaussNoise` | 30% | Tambah noise (grain) |
| `Normalize` | 100% | Standarisasi ke ImageNet stats |

### Visualisasi Augmentasi

```
Original          Augmented (contoh)
┌──────────┐     ┌──────────┐  ┌──────────┐  ┌──────────┐
│  🏠 🌊   │ →  │   🌊 🏠  │  │  🏠 🌊   │  │  ▓▓░░▓▓  │
│  🌳 🌳   │     │   🌳 🌳  │  │  🌳 🌳   │  │  ░░▓▓░░  │
└──────────┘     └──────────┘  └──────────┘  └──────────┘
                  (flipped)     (rotated)     (noise)
```

## 📐 Normalisasi ImageNet

```python
mean = [0.485, 0.456, 0.406]  # RGB mean
std = [0.229, 0.224, 0.225]   # RGB std
```

> **Mengapa normalisasi?**
> - Pretrained encoder (ResNet34) dilatih dengan nilai mean/std ini
> - Model akan lebih cepat converge

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Data augmentation seperti 'menciptakan variasi' dari foto yang sama"
> 2. "Dengan 203 gambar training + augmentasi, model melihat ribuan variasi berbeda"
> 3. "Augmentasi diterapkan ke **gambar DAN mask secara bersamaan** agar tetap aligned"
> 4. "Validation/Test TIDAK di-augment agar evaluasi konsisten"
> 5. "Batch size 8 = model melihat 8 gambar sekaligus per update"

## 💻 DataLoader Output

```python
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
# Output per batch: images (8, 3, 256, 256), masks (8, 1, 256, 256)
```

---

# 📌 PART 4: Model Architecture (U-Net dan U-Net++)

## 🎯 Tujuan
Memahami dan membuat dua arsitektur segmentasi:
1. U-Net dengan pretrained encoder
2. U-Net++ dengan pretrained encoder

## 🧠 Apa itu Semantic Segmentation?

```
┌─────────────────────────────────────────────────────────────────┐
│                    JENIS TASK COMPUTER VISION                    │
├─────────────────┬────────────────┬─────────────────────────────┤
│  Classification │ Object Detect. │    Semantic Segmentation    │
├─────────────────┼────────────────┼─────────────────────────────┤
│   "Ada banjir"  │  [Box: Banjir] │  Setiap pixel → flood/not   │
│   (1 label)     │  (Bounding box)│  (Pixel-wise label)         │
└─────────────────┴────────────────┴─────────────────────────────┘
```

## 🏗️ Arsitektur U-Net

### Struktur Dasar

```
INPUT (256×256×3)
    ↓
┌───────────────────────────────────────────────────────────────┐
│                         ENCODER PATH                          │
│  ┌─────┐    ┌─────┐    ┌─────┐    ┌─────┐    ┌─────┐        │
│  │Conv │→→→→│Conv │→→→→│Conv │→→→→│Conv │→→→→│Conv │        │
│  │ 64  │    │ 128 │    │ 256 │    │ 512 │    │1024 │        │
│  └──┬──┘    └──┬──┘    └──┬──┘    └──┬──┘    └──┬──┘        │
│     │Pool      │Pool      │Pool      │Pool      │            │
│     ↓          ↓          ↓          ↓          ↓            │
│  256×256    128×128     64×64      32×32      16×16          │
└─────┼──────────┼──────────┼──────────┼──────────┼────────────┘
      │          │          │          │          │
      │ SKIP     │ SKIP     │ SKIP     │ SKIP     │
      │ CONN     │ CONN     │ CONN     │ CONN     │
      ↓          ↓          ↓          ↓          ↓
┌─────┼──────────┼──────────┼──────────┼──────────┼────────────┐
│     │          │          │          │          │            │
│  ┌──┴──┐    ┌──┴──┐    ┌──┴──┐    ┌──┴──┐    ┌──┴──┐        │
│  │Conv │←←←←│Conv │←←←←│Conv │←←←←│Conv │←←←←│Conv │        │
│  │ 64  │    │ 128 │    │ 256 │    │ 512 │    │1024 │        │
│  └─────┘    └─────┘    └─────┘    └─────┘    └─────┘        │
│                         DECODER PATH                          │
└───────────────────────────────────────────────────────────────┘
    ↓
OUTPUT (256×256×1) → Binary Mask
```

### Komponen Utama U-Net

| Komponen | Fungsi |
|----------|--------|
| **Encoder** | Mengekstrak fitur, menurunkan resolusi |
| **Bottleneck** | Representasi paling compact |
| **Decoder** | Menaikkan resolusi kembali |
| **Skip Connection** | Menghubungkan encoder ke decoder (preserve detail) |

## 🏗️ Arsitektur U-Net++

### Perbedaan dengan U-Net

```
U-Net (Skip Connection Sederhana):
Encoder ──────────────────────────→ Decoder
    │                                  ↑
    └──────── Skip Connection ─────────┘

U-Net++ (Nested Skip Connection):
Encoder ──→ X₀₁ ──→ X₀₂ ──→ X₀₃ ──→ Decoder
    │        ↑       ↑       ↑          ↑
    │        │       │       │          │
    └────────┴───────┴───────┴──────────┘
         (Dense intermediate nodes)
```

### Keunggulan U-Net++

| Aspek | U-Net | U-Net++ |
|-------|-------|---------|
| Skip Connection | Direct (horizontal) | **Nested/Dense** |
| Semantic Gap | Besar | **Lebih kecil** |
| Feature Fusion | Sekali | **Bertahap** |
| Kompleksitas | Lebih rendah | Lebih tinggi |

## 🔧 Konfigurasi Model

```python
# U-Net dengan pretrained ResNet34
model = smp.Unet(
    encoder_name='resnet34',        # Backbone encoder
    encoder_weights='imagenet',     # Pretrained dari ImageNet
    in_channels=3,                  # Input RGB
    classes=1,                      # Output 1 channel (binary)
    activation=None                 # Raw logits
)

# U-Net++ dengan pretrained ResNet34
model = smp.UnetPlusPlus(
    encoder_name='resnet34',
    encoder_weights='imagenet',
    in_channels=3,
    classes=1,
    activation=None
)
```

## 🎯 Transfer Learning

### Apa itu Transfer Learning?

```
┌─────────────────────────────────────────────────────────────┐
│                    TRANSFER LEARNING                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ImageNet (14 juta gambar)                                  │
│         ↓                                                    │
│  ResNet34 belajar fitur dasar:                              │
│  • Edge detection                                            │
│  • Texture recognition                                       │
│  • Shape understanding                                       │
│         ↓                                                    │
│  TRANSFER → Flood Segmentation (290 gambar)                 │
│  • Fitur dasar sudah dipelajari ✓                           │
│  • Tinggal fine-tune untuk task baru                        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Keuntungan Transfer Learning

| Tanpa Pretrained | Dengan Pretrained |
|------------------|-------------------|
| Belajar dari nol | Fitur dasar sudah ada |
| Butuh data banyak | Bisa dengan data sedikit |
| Training lama | Training lebih cepat |
| Hasil kurang optimal | **Hasil lebih baik** |

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "U-Net seperti huruf 'U' - turun (encode) lalu naik (decode)"
> 2. "Skip connection menjaga detail halus yang hilang saat downsampling"
> 3. "U-Net++ memiliki koneksi lebih padat untuk reduce semantic gap"
> 4. "Pretrained encoder = sudah belajar dari 14 juta gambar ImageNet"
> 5. "Dengan transfer learning, 290 gambar sudah cukup untuk hasil bagus"

## 📊 Jumlah Parameter Model

```
Model 1: U-Net + ResNet34      → ~24,000,000 parameters
Model 2: U-Net++ + ResNet34    → ~24,000,000 parameters
```

---

# 📌 PART 5: Loss Function dan Metrics

## 🎯 Tujuan
1. Mendefinisikan fungsi loss untuk training
2. Mendefinisikan metrik evaluasi (IoU, Dice, Pixel Accuracy)

## 📉 Loss Function: Combined BCE + Dice Loss

### Formula

$$\mathcal{L}_{total} = 0.5 \times \mathcal{L}_{BCE} + 0.5 \times \mathcal{L}_{Dice}$$

### 1. Binary Cross-Entropy (BCE) Loss

$$\mathcal{L}_{BCE} = -\frac{1}{N}\sum_{i=1}^{N}[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

Dimana:
- $y_i$ = Ground truth (0 atau 1)
- $\hat{y}_i$ = Prediksi model (probabilitas 0-1)

**Intuisi:** Mengukur seberapa "yakin" model pada prediksinya

### 2. Dice Loss

$$\mathcal{L}_{Dice} = 1 - \frac{2 \times |P \cap G|}{|P| + |G|}$$

Dimana:
- $P$ = Prediksi (pixel yang diprediksi flood)
- $G$ = Ground truth (pixel yang sebenarnya flood)
- $P \cap G$ = Irisan (overlap)

**Intuisi:** Mengukur overlap antara prediksi dan ground truth

### Mengapa Kombinasi?

| Loss | Kelebihan | Kekurangan |
|------|-----------|------------|
| BCE | Stabil, gradien smooth | Sensitif class imbalance |
| Dice | Robust terhadap imbalance | Gradien tidak stabil di awal |
| **Combined** | **Dapat keduanya!** | - |

## 📏 Metrik Evaluasi

### 1. IoU (Intersection over Union) / Jaccard Index

```
      Prediksi          Ground Truth
    ┌──────────┐       ┌──────────┐
    │  ████    │       │    ████  │
    │  ████    │       │    ████  │
    └──────────┘       └──────────┘
          \               /
           \   Overlap   /
            \  ┌────┐   /
             \ │ ██ │  /
              \└────┘ /
               Union
```

$$IoU = \frac{|Prediksi \cap GroundTruth|}{|Prediksi \cup GroundTruth|} = \frac{TP}{TP + FP + FN}$$

| Nilai | Interpretasi |
|-------|--------------|
| 0.0 | Tidak ada overlap sama sekali |
| 0.5 | Overlap 50% |
| 1.0 | Prediksi sempurna |

### 2. Dice Coefficient / F1-Score

$$Dice = \frac{2 \times |Prediksi \cap GroundTruth|}{|Prediksi| + |GroundTruth|} = \frac{2TP}{2TP + FP + FN}$$

> **Hubungan IoU dan Dice:**
> $$Dice = \frac{2 \times IoU}{1 + IoU}$$
> Dice selalu ≥ IoU

### 3. Pixel Accuracy

$$Accuracy = \frac{TP + TN}{TP + TN + FP + FN}$$

> **Catatan:** Pixel accuracy bisa menyesatkan jika area flood kecil (class imbalance)

### Confusion Matrix untuk Segmentasi

```
                    Prediksi
                  Flood    Non-Flood
            ┌──────────┬──────────┐
Ground  Flood │   TP    │    FN    │
Truth        ├──────────┼──────────┤
     Non-Flood│   FP    │    TN    │
            └──────────┴──────────┘
```

| Term | Arti |
|------|------|
| **TP** (True Positive) | Prediksi flood, benar flood |
| **TN** (True Negative) | Prediksi non-flood, benar non-flood |
| **FP** (False Positive) | Prediksi flood, sebenarnya non-flood |
| **FN** (False Negative) | Prediksi non-flood, sebenarnya flood |

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Loss function adalah 'kompas' bagi model - memberi tahu seberapa salah prediksinya"
> 2. "Kita gabungkan BCE + Dice agar model belajar lebih stabil"
> 3. "IoU adalah metrik standar untuk segmentasi - makin tinggi makin bagus"
> 4. "IoU > 0.5 sudah dianggap decent, > 0.7 bagus, > 0.9 excellent"
> 5. "Pixel accuracy bisa misleading kalau area flood kecil (99% bisa benar tapi tidak detect flood sama sekali)"

---

# 📌 PART 6: Training dan Validation Functions

## 🎯 Tujuan
Membuat fungsi untuk:
1. Training satu epoch
2. Validasi satu epoch
3. Loop training lengkap dengan early stopping

## 🔄 Training Loop Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING LOOP                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  for epoch in range(NUM_EPOCHS):                            │
│      │                                                       │
│      ├──→ TRAINING PHASE ──────────────────────────────┐    │
│      │    model.train()                                │    │
│      │    for batch in train_loader:                   │    │
│      │        1. Forward pass    → outputs             │    │
│      │        2. Compute loss    → loss                │    │
│      │        3. Backward pass   → gradients           │    │
│      │        4. Update weights  → optimizer.step()    │    │
│      │    end                                          │    │
│      │    ← Kumpulkan metrics (loss, IoU, Dice) ───────┘    │
│      │                                                       │
│      ├──→ VALIDATION PHASE ────────────────────────────┐    │
│      │    model.eval()                                 │    │
│      │    with torch.no_grad():  ← Tidak update        │    │
│      │        for batch in val_loader:                 │    │
│      │            1. Forward pass                      │    │
│      │            2. Compute metrics                   │    │
│      │        end                                      │    │
│      │    ← Kumpulkan metrics ─────────────────────────┘    │
│      │                                                       │
│      └──→ SAVE BEST MODEL                                   │
│           if val_iou > best_iou:                            │
│               save model                                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## 💻 Komponen Training

### 1. Forward Pass
```python
outputs = model(images)  # Prediksi dari model
```

### 2. Compute Loss
```python
loss = criterion(outputs, masks)  # Bandingkan dengan ground truth
```

### 3. Backward Pass
```python
optimizer.zero_grad()  # Reset gradien
loss.backward()        # Hitung gradien
optimizer.step()       # Update weights
```

## 📊 History Tracking

```python
history = {
    'train_loss': [],     # Loss training per epoch
    'train_iou': [],      # IoU training per epoch
    'train_dice': [],     # Dice training per epoch
    'train_pixel_acc': [],
    'val_loss': [],       # Loss validasi per epoch
    'val_iou': [],        # IoU validasi per epoch
    'val_dice': [],
    'val_pixel_acc': []
}
```

## 🏆 Best Model Selection

```python
if val_metrics['iou'] > best_val_iou:
    best_val_iou = val_metrics['iou']
    torch.save(model.state_dict(), 'best_model.pth')
```

> **Best model disimpan berdasarkan Validation IoU tertinggi**, bukan training loss terendah!

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Training = belajar dari data, Validation = ujian tanpa melihat jawaban"
> 2. "Forward pass seperti 'mengerjakan soal', backward pass seperti 'mengoreksi kesalahan'"
> 3. "Kita simpan model TERBAIK berdasarkan validation, bukan training"
> 4. "Kenapa? Karena kita ingin model yang bagus di data baru, bukan yang hafal data training"

---

# 📌 PART 7: Training Models

## 🎯 Tujuan
Melatih kedua model (U-Net dan U-Net++) dengan konfigurasi yang sama.

## ⚙️ Konfigurasi Training

| Parameter | Nilai |
|-----------|-------|
| Jumlah Model | 2 (U-Net, U-Net++) |
| Epochs per model | 20 |
| Batch Size | 8 |
| Learning Rate | 1e-4 |
| Optimizer | Adam |
| Loss Function | BCE + Dice (0.5 : 0.5) |

## 📋 Model yang Dilatih

### Model 1: U-Net Baseline
```
┌────────────────────────────────────────┐
│  U-Net + Pretrained ResNet34 Encoder   │
│  • Arsitektur: U-Net standar            │
│  • Encoder: ResNet34 (ImageNet)         │
│  • Training time: ~40-50 menit          │
└────────────────────────────────────────┘
```

### Model 2: U-Net++
```
┌────────────────────────────────────────┐
│  U-Net++ + Pretrained ResNet34 Encoder │
│  • Arsitektur: U-Net++ (nested)         │
│  • Encoder: ResNet34 (ImageNet)         │
│  • Training time: ~60-75 menit          │
└────────────────────────────────────────┘
```

## 📊 Training Progress

```
Epoch 1/20
--------------------------------------------------
Training: 100%|██████████| 26/26 [00:45<00:00]
Validation: 100%|██████████| 6/6 [00:05<00:00]

Train - Loss: 0.5234, IoU: 0.4521, Dice: 0.5123
Val   - Loss: 0.4892, IoU: 0.4789, Dice: 0.5321
✓ Saved best model with IoU: 0.4789

Epoch 2/20
...
```

## ⏱️ Estimasi Waktu

| Model | Waktu Training |
|-------|----------------|
| U-Net | ~40-50 menit |
| U-Net++ | ~60-75 menit |
| **Total** | **~2-2.5 jam** |

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "U-Net++ lebih lambat karena memiliki lebih banyak koneksi"
> 2. "Kita menggunakan 20 epochs - cukup untuk model converge dengan 290 gambar"
> 3. "Setiap epoch, model melihat semua 203 gambar training sekali"
> 4. "Progress bar menunjukkan berapa batch yang sudah diproses"

## ✅ Output yang Diharapkan

```
🎉 ALL MODELS TRAINED SUCCESSFULLY!

Training Summary:
  Total time: 2.15 hours

  Model 1 - U-Net Baseline:
    Time: 45.2 min
    Best Val IoU: 0.XXXX

  Model 2 - U-Net++:
    Time: 67.8 min
    Best Val IoU: 0.XXXX

✓ Best models saved:
  - unet_baseline_best.pth
  - unetplusplus_best.pth
```

---

# 📌 PART 8: Visualisasi Training History

## 🎯 Tujuan
Membuat grafik learning curve untuk menganalisis proses training.

## 📈 4 Grafik yang Dibuat

```
┌─────────────────────────────────────────────────────────────┐
│                     TRAINING HISTORY                         │
├────────────────────────┬────────────────────────────────────┤
│        LOSS            │             IoU                     │
│                        │                                     │
│   ↑                    │   ↑                                │
│   │ ╲_____             │   │        _____                   │
│   │       ╲___train    │   │   ____/                        │
│   │           ╲____    │   │  /      val                    │
│   │                val │   │ /                              │
│   └───────────→        │   └───────────→                    │
│            Epochs      │            Epochs                   │
├────────────────────────┼────────────────────────────────────┤
│        DICE            │       PIXEL ACCURACY               │
│                        │                                     │
│   ↑                    │   ↑                                │
│   │        _____       │   │    ___________                 │
│   │   ____/            │   │   /                            │
│   │  /                 │   │  /                             │
│   │ /                  │   │ /                              │
│   └───────────→        │   └───────────→                    │
│            Epochs      │            Epochs                   │
└────────────────────────┴────────────────────────────────────┘
```

## 🔍 Cara Membaca Grafik

### Loss Curve
| Pola | Interpretasi |
|------|--------------|
| Train & Val turun bersama | ✅ Model belajar dengan baik |
| Train turun, Val naik | ⚠️ Overfitting |
| Train & Val stagnan | ⚠️ Model stuck |

### IoU/Dice Curve
| Pola | Interpretasi |
|------|--------------|
| Train & Val naik bersama | ✅ Model improving |
| Gap besar Train-Val | ⚠️ Overfitting |
| Val lebih tinggi dari Train | 🤔 Unusual, check augmentation |

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Loss turun = model semakin pintar membedakan flood/non-flood"
> 2. "IoU naik = prediksi model semakin overlap dengan ground truth"
> 3. "Kalau train loss turun tapi val loss naik = overfitting (hafal soal, tidak paham konsep)"
> 4. "Idealnya gap train-val kecil = model generalize dengan baik"

## ✅ Output: `training_history.png`

---

# 📌 PART 9: Evaluasi pada Test Set

## 🎯 Tujuan
Mengevaluasi performa final model pada test set yang belum pernah dilihat.

## 📊 Proses Evaluasi

```
┌─────────────────────────────────────────────────────────────┐
│                    EVALUATION PIPELINE                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Load best model weights                                 │
│     model.load_state_dict(torch.load('best_model.pth'))     │
│                                                              │
│  2. Set evaluation mode                                     │
│     model.eval()                                            │
│                                                              │
│  3. Inference tanpa gradient                                │
│     with torch.no_grad():                                   │
│         for images, masks in test_loader:                   │
│             predictions = model(images)                      │
│             calculate_metrics(predictions, masks)            │
│                                                              │
│  4. Aggregate metrics                                       │
│     Average IoU, Dice, Pixel Accuracy over all batches      │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## 📋 Tabel Perbandingan

```
============================================================
TEST SET METRICS COMPARISON
============================================================
Model                     IoU        Dice       Pixel Acc
------------------------------------------------------------
U-Net Baseline            0.XXXX     0.XXXX     0.XXXX
U-Net++                   0.XXXX     0.XXXX     0.XXXX
```

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Test set adalah 'ujian final' - data yang tidak pernah dilihat model"
> 2. "Kita load model TERBAIK berdasarkan validation IoU"
> 3. "Hasil test set adalah yang paling representatif untuk real-world performance"
> 4. "Jika test IoU jauh lebih rendah dari val IoU = overfitting ke validation set"

---

# 📌 PART 10 & 10.5: Visualisasi Hasil Segmentasi

## 🎯 Tujuan
Menampilkan hasil prediksi model secara visual untuk analisis kualitatif.

## 🖼️ Jenis Visualisasi

### 1. Side-by-Side Comparison

```
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│   Original  │  │   Ground    │  │  Prediction │
│   Image     │  │   Truth     │  │   (Model)   │
│             │  │             │  │             │
│  🏠 🌊 🌳   │  │  ⬛⬜⬜⬛  │  │  ⬛⬜⬜⬛  │
│  🌊 🌊 🏠   │  │  ⬜⬜⬜⬛  │  │  ⬜⬜⬛⬛  │
└─────────────┘  └─────────────┘  └─────────────┘
```

### 2. Overlay Visualization

```
┌──────────────────────┐  ┌──────────────────────┐
│   Ground Truth       │  │   Prediction         │
│   Overlay (Red)      │  │   Overlay (Blue)     │
│                      │  │                      │
│  [Image + Red mask]  │  │  [Image + Blue mask] │
└──────────────────────┘  └──────────────────────┘
```

## 🎨 Color Coding

| Warna | Arti |
|-------|------|
| 🔴 Red overlay | Ground truth mask |
| 🔵 Blue overlay | Model prediction |
| Overlap (purple) | Correct prediction |

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Visualisasi side-by-side memudahkan melihat akurasi prediksi"
> 2. "Overlay menunjukkan di mana model benar dan salah"
> 3. "Perhatikan edge/boundary - ini biasanya paling challenging"
> 4. "U-Net++ seharusnya lebih halus di bagian boundary"

## ✅ Output Files
- `U-Net Baseline_segmentation_results.png`
- `U-Net Baseline_segmentation_overlay.png`
- `U-Net++_segmentation_results.png`
- `U-Net++_segmentation_overlay.png`

---

# 📌 PART 11: Analisis Kasus Berhasil dan Gagal

## 🎯 Tujuan
Mengidentifikasi kasus di mana model bekerja baik dan di mana model gagal.

## 📊 Metode Analisis

```
1. Hitung IoU untuk setiap test sample
2. Sort berdasarkan IoU (tinggi → rendah)
3. Ambil 3 teratas = BEST CASES
4. Ambil 3 terbawah = WORST CASES
```

## 🏆 Best Cases Analysis

```
┌─────────────────────────────────────────────────────────────┐
│                    BEST CASES (Highest IoU)                  │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Case 1: IoU = 0.95                                         │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐                       │
│  │ Image   │ │ Ground  │ │ Predict │                       │
│  │         │ │ Truth   │ │         │ ← Almost perfect!     │
│  └─────────┘ └─────────┘ └─────────┘                       │
│                                                              │
│  Karakteristik: Clear boundaries, good contrast             │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## ❌ Worst Cases Analysis

```
┌─────────────────────────────────────────────────────────────┐
│                    WORST CASES (Lowest IoU)                  │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Case 1: IoU = 0.25                                         │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐                       │
│  │ Image   │ │ Ground  │ │ Predict │                       │
│  │         │ │ Truth   │ │         │ ← Banyak miss!        │
│  └─────────┘ └─────────┘ └─────────┘                       │
│                                                              │
│  Karakteristik: Ambiguous boundaries, similar colors        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## 🔍 Pattern Analysis

| Best Cases (Model Sukses) | Worst Cases (Model Gagal) |
|---------------------------|---------------------------|
| Kontras tinggi flood/non-flood | Kontras rendah |
| Boundary jelas | Boundary tidak jelas |
| Area flood besar & kontinu | Area flood kecil/tersebar |
| Pencahayaan baik | Pencahayaan buruk/shadow |

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Best cases menunjukkan kondisi ideal untuk model"
> 2. "Worst cases memberikan insight untuk improvement"
> 3. "Common failure: boundary tidak jelas, area kecil, warna mirip"
> 4. "Ini informasi penting untuk deployment - kapan model bisa diandalkan"

## ✅ Output Files
- `U-Net Baseline_success_failure_analysis.png`
- `U-Net++_success_failure_analysis.png`

---

# 📌 PART 12: Tabel Perbandingan dan Export Hasil

## 🎯 Tujuan
1. Membuat tabel perbandingan komprehensif
2. Export hasil ke berbagai format
3. Generate summary report

## 📊 Tabel Perbandingan Final

```
================================================================================
                        TABEL PERBANDINGAN LENGKAP
================================================================================
Model                  Parameters    Val IoU    Val Dice   Test IoU   Test Dice
--------------------------------------------------------------------------------
U-Net Baseline         24,438,753    0.XXXX     0.XXXX     0.XXXX     0.XXXX
U-Net++                24,956,801    0.XXXX     0.XXXX     0.XXXX     0.XXXX
--------------------------------------------------------------------------------
```

## 📈 Bar Chart Comparison

```
         Model Performance Comparison on Test Set
    
    1.0 ┤
        │         
    0.8 ┤  ████   
        │  ████  ████                              
    0.6 ┤  ████  ████  ████                        
        │  ████  ████  ████                        
    0.4 ┤  ████  ████  ████                        
        │  ████  ████  ████                        
    0.2 ┤  ████  ████  ████                        
        │  ████  ████  ████                        
    0.0 └──────────────────────────────────────
           IoU    Dice   Pixel Acc
        
        ████ U-Net Baseline    ████ U-Net++
```

## 📁 File Output

| File | Konten |
|------|--------|
| `model_comparison.csv` | Tabel lengkap dalam format CSV |
| `detailed_metrics.csv` | Metrik test set detail |
| `metrics_comparison_chart.png` | Bar chart perbandingan |
| `experiment_summary.txt` | Laporan teks lengkap |
| `unet_baseline_best.pth` | Model weights U-Net |
| `unetplusplus_best.pth` | Model weights U-Net++ |

## 📝 Experiment Summary Report

```
================================================================
LAPORAN HASIL EKSPERIMEN SEGMENTASI CITRA
================================================================
Tanggal: 2025-12-03
Dataset: Total 290 images
- Training: 203 images
- Validation: 43 images
- Test: 44 images

Hyperparameters:
- Image Size: 256x256
- Batch Size: 8
- Epochs: 20
- Learning Rate: 0.0001
- Loss Function: Combined BCE + Dice Loss

================================================================
HASIL EVALUASI TEST SET
================================================================

U-Net Baseline:
  - IoU: 0.XXXX
  - Dice: 0.XXXX
  - Pixel Accuracy: 0.XXXX

U-Net++:
  - IoU: 0.XXXX
  - Dice: 0.XXXX
  - Pixel Accuracy: 0.XXXX

================================================================
KESIMPULAN
================================================================
[Analisis perbandingan kedua model]
```

## 🎤 Speaker Notes (Poin untuk Dijelaskan)

> **Untuk Audience:**
> 1. "Tabel ini merangkum seluruh eksperimen dalam satu tampilan"
> 2. "CSV files bisa dibuka di Excel untuk analisis lebih lanjut"
> 3. "Model weights (.pth) bisa digunakan untuk deployment"
> 4. "Summary report cocok untuk dokumentasi proyek"

---

# 🎯 KESIMPULAN EKSPERIMEN

## Ringkasan

### Apa yang Dilakukan
1. ✅ Download dataset Flood Area Segmentation dari Kaggle
2. ✅ Preprocessing & augmentasi data
3. ✅ Implementasi U-Net dan U-Net++ dengan pretrained encoder
4. ✅ Training kedua model dengan konfigurasi sama
5. ✅ Evaluasi komprehensif pada test set
6. ✅ Analisis visual dan kuantitatif

### Perbandingan Model

| Aspek | U-Net | U-Net++ |
|-------|-------|---------|
| Kompleksitas | Lebih sederhana | Lebih kompleks |
| Training Time | Lebih cepat | Lebih lambat |
| IoU | XX% | XX% |
| Cocok untuk | Baseline, resource limited | Akurasi tinggi |

## 💡 Key Takeaways

1. **Transfer Learning** sangat membantu dengan dataset kecil (290 gambar)
2. **Data Augmentation** penting untuk mencegah overfitting
3. **Combined Loss** (BCE + Dice) memberikan training yang stabil
4. **U-Net++** umumnya lebih baik di boundary detection

## 🚀 Future Improvements

1. Coba encoder berbeda (EfficientNet, ResNet50)
2. Tambah post-processing (CRF, morphological operations)
3. Experiment dengan image size lebih besar
4. Implement deep supervision untuk U-Net++

---

# 📎 APPENDIX

## A. Glossary

| Term | Definisi |
|------|----------|
| **Semantic Segmentation** | Pelabelan setiap pixel dalam gambar |
| **Encoder** | Bagian yang mengekstrak fitur (downsampling) |
| **Decoder** | Bagian yang merekonstruksi output (upsampling) |
| **Skip Connection** | Koneksi langsung encoder-decoder |
| **Pretrained** | Model yang sudah dilatih pada dataset lain |
| **IoU** | Intersection over Union - metrik overlap |
| **Dice** | Harmonic mean precision & recall |
| **Epoch** | Satu kali melihat seluruh training data |
| **Batch** | Subset data yang diproses bersamaan |
| **Overfitting** | Model terlalu "hafal" training data |

## B. Referensi

1. Ronneberger et al. (2015) - "U-Net: Convolutional Networks for Biomedical Image Segmentation"
2. Zhou et al. (2018) - "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"
3. He et al. (2016) - "Deep Residual Learning for Image Recognition" (ResNet)

## C. Library Documentation

- PyTorch: https://pytorch.org/docs
- Segmentation Models PyTorch: https://github.com/qubvel/segmentation_models.pytorch
- Albumentations: https://albumentations.ai/docs

---

*Handbook ini dibuat untuk mendampingi presentasi eksperimen segmentasi flood area menggunakan U-Net dan U-Net++.*

**Last Updated:** December 2025
