# UDISE OCR Tkinter Tool (v2 Minimal)

This is a simplified UI-focused version of your app.

## Kept features
- OMR image preview (full image + ROI preview)
- ROI selection from image
- Move ROI with `Up / Down / Left / Right`
- Zoomable ROI picker (`Zoom +`, `Zoom -`, `100%`, `Fit`, mouse wheel)
- Model loading (`keras`/`torch`) and prediction
- Digit previews with predicted value and confidence
- Excel import/export for row-wise workflow
- URL queue scanning from Excel (`Scan URLs`)
- One-by-one navigation (`Previous` / `Next`)
- Single prediction write-back (`Predict + Write`)
- Bulk processing for all scanned URLs (`Run All URLs`)
- Dynamic gridline suppression in preprocessing (removes box lines, especially vertical separators)

## Removed from v1
- Full batch processing and production tab
- Logs tab and manual review workflow
- API/Groq integration
- Grid tuning/fine offset editors
- Advanced preprocess control panel

## Quick start
```bash
cd v2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install tensorflow
python3 udise_ocr_tkinter_app.py
```

## Train a better model (larger dataset)
Use the new training script to train on a larger handwritten digit dataset:

```bash
pip install -r requirements.txt
pip install tensorflow
python train_digit_model.py --dataset mnist_plus_emnist --epochs 22 --output-model models/udise_digit_model_large.keras
```

Notes:
- `mnist_plus_emnist` trains on MNIST + EMNIST Digits (much larger than MNIST alone).
- First EMNIST run downloads data automatically via TensorFlow Datasets.
- Model config is saved automatically at `models/udise_digit_model_large.keras.json`.
- If EMNIST loading fails with `No module named 'importlib_resources'`, run:
  `pip install importlib-resources`

Alternative datasets:
```bash
python train_digit_model.py --dataset emnist_digits --output-model models/udise_digit_model_emnist.keras
python train_digit_model.py --dataset mnist --output-model models/udise_digit_model_mnist.keras
```

After training:
1. Open Tkinter app.
2. Load `models/udise_digit_model_large.keras` using `Load Model`.
3. If auto-picked config is not loaded, browse and load `models/udise_digit_model_large.keras.json`.

## Usage flow
1. Select `Excel Input` and optional `Output` Excel.
2. Set `Sheet`, `Src Col` (image URL column), `Out Col` (UDISE result column), and `Start Row`.
3. Click `Scan URLs` to build the row queue.
4. Click `Load Row Image` for current row, or use `Previous`/`Next` to move through rows.
5. Load the model.
6. Select the correct ROI once and fine-adjust with arrow buttons.
7. For single row: click `Predict + Write`.
8. For full sheet utility run: click `Run All URLs` to process all scanned rows and write predictions in output column.
