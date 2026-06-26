# Customer Churn Prediction - UAS Bengkel Koding Data Science

Folder ini berisi versi coding dengan struktur dan gaya penulisan berbeda dari notebook awal, tetapi tetap mengikuti poin tugas UAS.

## Isi Folder

- `churn_uas_restyle.ipynb`  
  Notebook utama berisi EDA, direct modeling, preprocessing, hyperparameter tuning, feature selection, evaluasi 9 eksperimen, dan penyimpanan model.
- `src/`  
  Kumpulan fungsi pendukung untuk preprocessing, training, evaluasi, dan konfigurasi.
- `app.py`  
  Aplikasi Streamlit untuk deployment model terbaik.
- `requirements.txt`  
  Dependensi untuk menjalankan notebook dan Streamlit Cloud.
- `data/`  
  Tempat menyimpan dataset CSV dari Kaggle.
- `artifacts/`  
  Output model dan metadata setelah notebook dijalankan.

## Cara Menjalankan

1. Letakkan dataset pada folder `data/` dengan nama:
   `Sales - Marketing customer dataset.csv`

2. Install library:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan notebook:
   ```bash
   jupyter notebook churn_uas_restyle.ipynb
   ```

4. Setelah notebook selesai, file berikut akan otomatis dibuat:
   - `artifacts/best_churn_model.joblib`
   - `artifacts/churn_model_metadata.joblib`
   - `artifacts/model_comparison.csv`

5. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```

## Catatan Penyesuaian terhadap Soal

- EDA mencakup head, info, statistik deskriptif, missing value, distribusi churn, dan heatmap korelasi.
- Direct modeling memakai 3 kategori model: konvensional, ensemble bagging, dan ensemble voting.
- Modeling preprocessing mencakup missing value, duplikasi, outlier handling, encoding, scaling setelah split, dan penghapusan fitur tidak relevan.
- Tuning memakai GridSearchCV, best parameter, feature importance, dan feature selection.
- Total evaluasi menjadi 9 model dari 3 model x 3 skenario.
- Deployment disiapkan melalui Streamlit, file model, metadata, requirements, dan struktur folder GitHub-ready.