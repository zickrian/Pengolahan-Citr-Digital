# 📋 PEMBAGIAN PRESENTASI - 5 ORANG
## Eksperimen U-Net vs U-Net++ untuk Flood Area Segmentation

---

# 🎯 ANALISIS BOBOT MATERI

| Part | Materi | Kesulitan | Durasi Est. |
|------|--------|-----------|-------------|
| Overview | Pengantar & Tujuan | ⭐ Mudah | 2 menit |
| Part 1 | Import Library | ⭐ Mudah | 2 menit |
| Part 2 | Data Preparation | ⭐⭐ Sedang | 4 menit |
| Part 3 | Data Augmentation | ⭐⭐ Sedang | 4 menit |
| Part 4 | Model Architecture | ⭐⭐⭐ Sulit | 5 menit |
| Part 5 | Loss Function & Metrics | ⭐⭐⭐ Sulit | 5 menit |
| Part 6 | Training Functions | ⭐⭐ Sedang | 3 menit |
| Part 7 | Training Models | ⭐⭐ Sedang | 3 menit |
| Part 8 | Training History Viz | ⭐ Mudah | 3 menit |
| Part 9 | Evaluasi Test Set | ⭐⭐ Sedang | 3 menit |
| Part 10-10.5 | Visualisasi Hasil | ⭐ Mudah | 4 menit |
| Part 11 | Analisis Success/Failure | ⭐⭐ Sedang | 3 menit |
| Part 12 | Perbandingan & Kesimpulan | ⭐⭐ Sedang | 4 menit |

**Total Estimasi: ~45 menit** (termasuk demo & tanya jawab)

---

# 👥 PEMBAGIAN UNTUK 5 ORANG

## 📌 ORANG 1: PEMBUKA & DATA
**Durasi: ~8-9 menit**

### Materi yang Dibawakan:
| Section | Isi | Durasi |
|---------|-----|--------|
| **Overview** | Tujuan eksperimen, dataset, hasil yang diharapkan | 2 menit |
| **Part 1** | Import library (sebutkan library utama) | 2 menit |
| **Part 2** | Data preparation, struktur dataset, split data | 4 menit |

### Poin Penting untuk Dijelaskan:
1. ✅ "Eksperimen ini membandingkan U-Net vs U-Net++ untuk segmentasi area banjir"
2. ✅ "Dataset dari Kaggle berisi ~290 gambar satellite/aerial"
3. ✅ "Data dibagi 70% training, 15% validation, 15% test"
4. ✅ "Kita pakai PyTorch + library segmentation_models_pytorch"

### Tips Presentasi:
- Tunjukkan sample gambar dan mask
- Jelaskan kenapa split data penting (hindari overfitting)
- Sebutkan device (GPU/CPU) yang dipakai

---

## 📌 ORANG 2: DATA AUGMENTATION & PREPROCESSING
**Durasi: ~8-9 menit**

### Materi yang Dibawakan:
| Section | Isi | Durasi |
|---------|-----|--------|
| **Part 3** | Data Augmentation (semua teknik) | 5 menit |
| **Part 3** | Hyperparameter & DataLoader | 3 menit |

### Poin Penting untuk Dijelaskan:
1. ✅ "Data augmentation = memperbanyak variasi data secara artifisial"
2. ✅ Jelaskan setiap augmentasi:
   - HorizontalFlip, VerticalFlip (mirror)
   - RandomRotate90 (putar 90°)
   - ShiftScaleRotate (geser, zoom, putar)
   - RandomBrightnessContrast (ubah terang/gelap)
   - GaussNoise (tambah noise)
3. ✅ "Normalisasi menggunakan nilai mean/std ImageNet"
4. ✅ "Batch size = 8, Image size = 256x256"

### Tips Presentasi:
- Tunjukkan visualisasi before/after augmentasi
- Jelaskan KENAPA augmentasi penting (mencegah overfitting)
- Tekankan bahwa mask juga di-augment bersamaan

---

## 📌 ORANG 3: ARSITEKTUR MODEL (BAGIAN TERSULIT)
**Durasi: ~9-10 menit**

### Materi yang Dibawakan:
| Section | Isi | Durasi |
|---------|-----|--------|
| **Part 4** | Penjelasan Semantic Segmentation | 2 menit |
| **Part 4** | Arsitektur U-Net | 3 menit |
| **Part 4** | Arsitektur U-Net++ | 3 menit |
| **Part 4** | Transfer Learning & Pretrained Encoder | 2 menit |

### Poin Penting untuk Dijelaskan:

#### Semantic Segmentation:
> "Berbeda dengan classification (1 label per gambar), segmentation memberikan label ke SETIAP PIXEL"

#### U-Net:
1. ✅ Bentuk seperti huruf "U" - turun (encoder) lalu naik (decoder)
2. ✅ **Encoder**: Mengekstrak fitur, menurunkan resolusi
3. ✅ **Decoder**: Menaikkan resolusi, menghasilkan mask
4. ✅ **Skip Connection**: Menghubungkan encoder-decoder untuk menjaga detail

#### U-Net++:
1. ✅ "Perbedaan utama: skip connection yang lebih PADAT (nested)"
2. ✅ "Ada node intermediate antara encoder dan decoder"
3. ✅ "Mengurangi semantic gap antara fitur encoder dan decoder"

#### Transfer Learning:
1. ✅ "Encoder (ResNet34) sudah dilatih di 14 juta gambar ImageNet"
2. ✅ "Fitur dasar (edge, texture) sudah dipelajari"
3. ✅ "Dengan 290 gambar kita tetap bisa dapat hasil bagus"

### Tips Presentasi:
- **WAJIB** gambar diagram arsitektur U-Net dan U-Net++
- Gunakan analogi sederhana: "Encoder = zoom out, Decoder = zoom in"
- Jelaskan skip connection dengan visual

---

## 📌 ORANG 4: LOSS FUNCTION, METRICS & TRAINING
**Durasi: ~9-10 menit**

### Materi yang Dibawakan:
| Section | Isi | Durasi |
|---------|-----|--------|
| **Part 5** | Loss Function (BCE + Dice) | 3 menit |
| **Part 5** | Metrics (IoU, Dice, Pixel Accuracy) | 3 menit |
| **Part 6-7** | Training Loop & Proses Training | 3 menit |

### Poin Penting untuk Dijelaskan:

#### Loss Function:
1. ✅ "Loss function adalah 'kompas' - memberi tahu model seberapa salah prediksinya"
2. ✅ **BCE Loss**: Mengukur keyakinan prediksi per pixel
3. ✅ **Dice Loss**: Mengukur overlap prediksi dengan ground truth
4. ✅ "Kita gabungkan keduanya (50:50) untuk training yang stabil"

#### Metrics:
1. ✅ **IoU (Intersection over Union)**: 
   - "Area overlap dibagi area gabungan"
   - "IoU > 0.5 = decent, > 0.7 = bagus, > 0.9 = excellent"
2. ✅ **Dice Coefficient**: "Mirip IoU tapi rumus berbeda, selalu ≥ IoU"
3. ✅ **Pixel Accuracy**: "Persentase pixel yang benar (tapi bisa misleading!)"

#### Training:
1. ✅ "Training = forward pass → hitung loss → backward pass → update weights"
2. ✅ "Validation = mengecek performa tanpa update weights"
3. ✅ "Model terbaik disimpan berdasarkan Validation IoU tertinggi"
4. ✅ "20 epochs, learning rate 1e-4, optimizer Adam"

### Tips Presentasi:
- Tunjukkan formula dengan visual sederhana
- Gunakan diagram Venn untuk jelaskan IoU
- Jelaskan confusion matrix (TP, TN, FP, FN)

---

## 📌 ORANG 5: HASIL, ANALISIS & KESIMPULAN
**Durasi: ~9-10 menit**

### Materi yang Dibawakan:
| Section | Isi | Durasi |
|---------|-----|--------|
| **Part 8** | Training History (Learning Curve) | 2 menit |
| **Part 9** | Evaluasi Test Set | 2 menit |
| **Part 10-10.5** | Visualisasi Hasil Segmentasi | 2 menit |
| **Part 11** | Analisis Success/Failure Cases | 2 menit |
| **Part 12** | Perbandingan Final & Kesimpulan | 2 menit |

### Poin Penting untuk Dijelaskan:

#### Training History:
1. ✅ "Loss turun = model makin pintar"
2. ✅ "IoU naik = prediksi makin overlap dengan ground truth"
3. ✅ "Jika train loss turun tapi val loss naik = OVERFITTING"

#### Evaluasi & Visualisasi:
1. ✅ Tunjukkan tabel perbandingan U-Net vs U-Net++
2. ✅ Tampilkan sample prediksi (Image | Ground Truth | Prediction)
3. ✅ Jelaskan overlay visualization (merah = GT, biru = prediksi)

#### Analisis Success/Failure:
1. ✅ "Best cases: boundary jelas, kontras tinggi"
2. ✅ "Worst cases: boundary kabur, area kecil, warna mirip background"
3. ✅ "Ini penting untuk tahu kapan model bisa diandalkan"

#### Kesimpulan:
1. ✅ Sebutkan model mana yang lebih baik (berdasarkan IoU)
2. ✅ "Transfer learning sangat membantu dengan dataset kecil"
3. ✅ "U-Net++ lebih bagus di boundary tapi lebih lambat"
4. ✅ Future improvements (encoder lain, post-processing, dll)

### Tips Presentasi:
- Tampilkan banyak VISUAL (grafik, gambar hasil)
- Bandingkan hasil kedua model side-by-side
- Akhiri dengan takeaways yang jelas

---

# 📊 RINGKASAN PEMBAGIAN

| Orang | Materi | Kesulitan | Durasi |
|-------|--------|-----------|--------|
| **Orang 1** | Overview + Part 1-2 (Intro & Data) | ⭐⭐ Sedang | ~8 menit |
| **Orang 2** | Part 3 (Augmentation & DataLoader) | ⭐⭐ Sedang | ~8 menit |
| **Orang 3** | Part 4 (Model Architecture) | ⭐⭐⭐ Sulit | ~9 menit |
| **Orang 4** | Part 5-7 (Loss, Metrics, Training) | ⭐⭐⭐ Sulit | ~9 menit |
| **Orang 5** | Part 8-12 (Hasil & Kesimpulan) | ⭐⭐ Sedang | ~9 menit |

---

# ⚖️ JUSTIFIKASI KEADILAN

### Prinsip Pembagian:
1. **Materi sulit = porsi lebih sedikit** (Orang 3 & 4 dapat materi berat tapi section lebih sedikit)
2. **Materi mudah = porsi lebih banyak** (Orang 1, 2, 5 dapat lebih banyak section tapi lebih ringan)
3. **Durasi seimbang** (~8-9 menit per orang)

### Perbandingan Beban:

| Orang | Jumlah Part | Tingkat Kesulitan | Durasi | Balance |
|-------|-------------|-------------------|--------|---------|
| 1 | 3 (Overview, 1, 2) | Mudah-Sedang | 8 menit | ✅ Fair |
| 2 | 1 (Part 3 lengkap) | Sedang | 8 menit | ✅ Fair |
| 3 | 1 (Part 4 lengkap) | **SULIT** | 9 menit | ✅ Fair |
| 4 | 3 (5, 6, 7) | **SULIT** | 9 menit | ✅ Fair |
| 5 | 5 (8, 9, 10, 11, 12) | Mudah-Sedang | 9 menit | ✅ Fair |

> **Catatan:** Orang 5 dapat banyak part tapi semuanya visualisasi/hasil yang lebih mudah dijelaskan

---

# 💡 TIPS TAMBAHAN

## Persiapan Bersama:
1. ✅ Pastikan semua orang PAHAM keseluruhan eksperimen (bukan cuma bagiannya)
2. ✅ Buat transisi antar presenter yang mulus
3. ✅ Siapkan backup jika ada pertanyaan di luar bagian masing-masing

## Saat Presentasi:
1. ✅ Gunakan pointer/highlight saat menunjuk kode
2. ✅ Jangan baca slide, jelaskan dengan kata-kata sendiri
3. ✅ Siap-siap pertanyaan teknis (terutama Orang 3 & 4)

## Pembagian Q&A:
- Pertanyaan tentang data → Orang 1 & 2
- Pertanyaan tentang model/arsitektur → Orang 3
- Pertanyaan tentang training/metrics → Orang 4
- Pertanyaan tentang hasil/performa → Orang 5

---

*Semoga presentasinya sukses! 🎉*
