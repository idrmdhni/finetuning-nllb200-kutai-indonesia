# Adaptasi Model NLLB-200 melalui *Fine-Tuning* pada Penerjemahan Bahasa Kutai ke Bahasa Indonesia

Repositori ini memuat kode program eksperimen, daftar dependensi, serta berkas ringkasan hasil penelitian skripsi berjudul **"Adaptasi Model NLLB-200 melalui *Fine-Tuning* pada Penerjemahan Bahasa Kutai ke Bahasa Indonesia"** (versi **v1.0** — Seminar Hasil / Ujian Akhir).

## Identitas Penelitian

| Keterangan | Detail |
| :--- | :--- |
| **Peneliti** | Mohammad Indra Ramadhani (`2311102441097`) |
| **Dosen Pembimbing** | Naufal Azmi Verdikha, S.Kom., M.Eng. |
| **Program Studi** | S1 Teknik Informatika, Fakultas Sains dan Teknologi |
| **Institusi** | Universitas Muhammadiyah Kalimantan Timur (UMKT) |
| **Tahun** | 2026 |
| **Versi Repositori** | `v1.0` |

## Ringkasan Penelitian

Penelitian ini mengukur perubahan skor **SacreBLEU** dan **COMET** model pra-latih multibahasa `facebook/nllb-200-distilled-600M` sesudah *full fine-tuning* (10 *epoch*, memakai kode bahasa Indonesia `ind_Latn` sebagai pengganti kode bahasa Kutai) dibandingkan model awal pra-latih (*zero-shot*) pada penerjemahan teks satu arah dari **bahasa Melayu Kutai standar (dialek Melanti)** ke bahasa Indonesia.

Evaluasi kuantitatif dilakukan secara *out-of-fold* melalui skema **5-Fold Cross-Validation** (`SEED = 42`) terhadap 3.513 pasangan kalimat hasil penyaringan semantik LaBSE (ambang *cosine similarity* ≥ 0,75). Sebagai pelengkap pembahasan, dilakukan pemeriksaan kesalahan leksikal, sintaksis, dan semantik pada 15 sampel kalimat uji terpilih (tiga kalimat per *fold*).

## Struktur Folder Repositori

```text
.
├── notebooks/
│   └── Fine_Tuning_NLLB_KFold-v3.ipynb   # Notebook eksperimen lengkap (siap dijalankan di Google Colab)
├── results/
│   ├── grafik_perbandingan_nllb.png               # Grafik perbandingan rata-rata SacreBLEU dan COMET (×100)
│   ├── log_epoch_fold_1.csv                       # Log train_loss dan eval_loss per epoch (Fold 1)
│   ├── log_epoch_fold_2.csv                       # Log train_loss dan eval_loss per epoch (Fold 2)
│   ├── log_epoch_fold_3.csv                       # Log train_loss dan eval_loss per epoch (Fold 3)
│   ├── log_epoch_fold_4.csv                       # Log train_loss dan eval_loss per epoch (Fold 4)
│   ├── log_epoch_fold_5.csv                       # Log train_loss dan eval_loss per epoch (Fold 5)
│   ├── rekap_frekuensi_kesalahan_terjemahan.csv   # Rekapitulasi kesalahan 15 sampel (Tabel 3.14)
│   ├── ringkasan_evaluasi_sebelum_sesudah.csv     # Ringkasan skor SacreBLEU & COMET per fold
│   ├── sampel_15_analisis_kesalahan.csv           # Data anotasi manual 15 sampel terpilih
│   └── tabel_lampiran_15_sampel_kesalahan.csv     # Tabel terformat 15 sampel untuk Lampiran 2
├── .gitignore
├── README.md
└── requirements.txt
```

> **Catatan kebersihan notebook:** Sel pengujian kalimat kustom (*"Pengujian Kalimat Uji Kustom"*) telah dihapus dari `notebooks/Fine_Tuning_NLLB_KFold-v3.ipynb` sebelum diunggah agar seluruh hasil yang ditampilkan pada notebook bersumber murni dari evaluasi *out-of-fold* yang sahih.

## Data Penelitian & Cara Memperoleh Data

Sesuai ketentuan Program Studi Teknik Informatika UMKT, **korpus paralel mentah tidak diunggah ke repositori ini**. Seluruh berkas korpus mentah, keluaran per kalimat, serta bobot model hasil pelatihan juga dikecualikan melalui `.gitignore`.

* **Sumber resmi:** Terbitan **Balai Bahasa Provinsi Kalimantan Timur**, terdiri atas `7.629` pasangan kalimat awal dari:
  1. *Kamus Bahasa Kutai–Bahasa Indonesia* (`2.826` pasangan kalimat; nomor 1–2826).
  2. Buku cerita dwibahasa Kutai–Indonesia (`4.803` pasangan kalimat; nomor 2827–7629).
* **Ragam bahasa:** Bahasa Melayu Kutai standar (dialek Melanti/Tenggarong) berdasarkan konfirmasi konsultasi dengan Balai Bahasa Provinsi Kalimantan Timur.
* **Cara memperoleh data:** Pihak yang memerlukan akses korpus untuk keperluan verifikasi atau penelitian lanjutan dapat mengajukan permohonan izin pemanfaatan data melalui **Program Studi Teknik Informatika UMKT** atau langsung kepada **Balai Bahasa Provinsi Kalimantan Timur**.
* **Format berkas masukan:** Setelah diperoleh, susun korpus dalam format CSV berpemisah `|` (`encoding="utf-8-sig"`) dengan kolom `sentence_id|kutai|indonesia` (atau `sentence_id|kutai_text|id_text`), lalu simpan di Google Drive pada jalur:
  ```text
  /content/drive/MyDrive/NLLB/dataset.csv
  ```

## Spesifikasi Lingkungan & Konfigurasi Eksperimen

### Lingkungan Komputasi Acuan
* **Platform:** Google Colab (`Ubuntu 24.04.5 LTS`, terhubung ke Google Drive)
* **GPU:** NVIDIA L4 (`VRAM 22,03 GiB`, `NVIDIA Driver 580.82.07`, `CUDA 13.0`)
* **CPU / RAM:** Intel Xeon @ 2.20 GHz (6 *core*, 12 *thread*) / `52,96 GiB`
* **Bahasa & *Framework*:** `Python 3.13.18`, `PyTorch 2.14.1+cu130`

### Model Pra-Latih
* **Penerjemahan utama:** `facebook/nllb-200-distilled-600M`
* **Penyaringan semantik:** `sentence-transformers/LaBSE`
* **Evaluasi neural:** `Unbabel/wmt22-comet-da`

### Parameter Kunci
| Tahap | Parameter | Nilai |
| :--- | :--- | :--- |
| Penyaringan LaBSE | Ambang *cosine similarity* | `>= 0,75` (`7.599` → `3.513` pasangan kalimat) |
| Pembagian data | *5-Fold Cross-Validation* | `n_splits=5`, `shuffle=True`, `SEED=42` |
| Bahasa & tokenisasi | `src_lang`, `tgt_lang`, `forced_bos_token_id` | `ind_Latn` (`256075`), `max_length=128` |
| *Fine-tuning* | `learning_rate` / `weight_decay` / `optim` | `5e-5` / `0,01` / `"adafactor"` |
| *Fine-tuning* | `num_train_epochs` / `save_strategy` | `10` / `"no"` (simpan 1 kali di akhir *fold*) |
| *Batch* & memori | `train_batch` / `grad_accum` / `eval_batch` | `4` / `2` (*effective* `8`) / `8`, `fp16=True`, `gradient_checkpointing=True` |
| Generasi terjemahan | Strategi *decoding* | *Greedy decoding* (bawaan `model.generate()`), `max_new_tokens=128` |

## Langkah Menjalankan Eksperimen

1. **Siapkan berkas di Google Drive:** Unggah korpus paralel ke `/content/drive/MyDrive/NLLB/dataset.csv` sesuai format pada bagian *Data Penelitian & Cara Memperoleh Data*.
2. **Buka notebook di Google Colab:** Buka `notebooks/Fine_Tuning_NLLB_KFold-v3.ipynb` dan pilih *runtime* GPU (**NVIDIA L4** atau **T4**).
3. **Mount Google Drive:** Jalankan bagian **1. Mount Google Drive** untuk menghubungkan direktori `/content/drive`.
4. **Instalasi pustaka:** Jalankan bagian **2. Instalasi Library** (atau pasang menggunakan `requirements.txt` disertai `unbabel-comet==2.2.7` secara terpisah):
   ```bash
   pip install -r requirements.txt
   pip install "unbabel-comet==2.2.7" --no-deps
   ```
   Setelah instalasi selesai, lakukan **`Runtime -> Restart session`**, lalu jalankan sel **Verifikasi Import Library & Spesifikasi Lingkungan Penelitian**.
5. **Jalankan sel secara berurutan:**
   * Bagian **3–4:** Pemuatan korpus, pembersihan, pemeriksaan kualitas, dan penyaringan LaBSE.
   * Bagian **5:** Pembagian data dengan *5-Fold Cross-Validation*.
   * Bagian **6:** Inisialisasi model, pengujian model awal (*zero-shot*), *fine-tuning* 10 *epoch* per *fold*, verifikasi skala `train_loss`, dan generasi terjemahan *out-of-fold*.
   * Bagian **7:** Evaluasi **SacreBLEU**, **COMET**, analisis/visualisasi ringkasan akhir, serta pemilihan dan rekapitulasi 15 sampel analisis kesalahan (**Bagian D**).

## Ringkasan Hasil Eksperimen

Hasil evaluasi *out-of-fold* terhadap 3.513 kalimat uji tersaring (dirangkum dari `results/ringkasan_evaluasi_sebelum_sesudah.csv`):

| Fold | SacreBLEU Sebelum | SacreBLEU Sesudah | Selisih SacreBLEU | COMET Sebelum | COMET Sesudah | Selisih COMET |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 24,88 | 51,77 | +26,89 | 0,7790 | 0,8938 | +0,1148 |
| Fold 2 | 23,67 | 52,51 | +28,84 | 0,7856 | **0,9001** | +0,1145 |
| Fold 3 | 24,32 | **53,09** | +28,77 | 0,7828 | 0,8946 | +0,1118 |
| Fold 4 | 22,86 | 50,21 | +27,35 | 0,7805 | 0,8903 | +0,1098 |
| Fold 5 | 23,97 | 52,34 | +28,37 | 0,7861 | 0,8980 | +0,1119 |
| **Rata-rata** | **23,94** | **51,98** | **+28,04** | **0,7828** | **0,8954** | **+0,1126** |
| **Simpangan Baku** | **0,67** | **0,98** | **—** | **0,0028** | **0,0034** | **—** |

> **Catatan teknis skala `train_loss`:** Pada `transformers 4.47.1` dengan `gradient_accumulation_steps = 2`, nilai `train_loss` mentah yang tercatat di `results/log_epoch_fold_1.csv` hingga `log_epoch_fold_5.csv` merupakan jumlah dari dua *batch* kecil. Oleh karena itu, pada **Tabel 3.9** naskah skripsi seluruh nilai `train_loss` dibagi **2** agar sebanding dengan skala `eval_loss`, sebagaimana dapat diperiksa ulang melalui sel **Verifikasi Skala `train_loss`** (`trainer.evaluate(train_dataset)`) di dalam notebook.
