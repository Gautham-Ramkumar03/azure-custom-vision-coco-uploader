<div align="center">

# 📤 Azure Custom Vision — COCO Dataset Uploader

**Push a COCO object-detection dataset straight into Azure Custom Vision — one command, no clicking through the portal.**

It creates the project, converts COCO bounding boxes to Custom Vision regions, creates tags automatically, and uploads everything in batches.

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Azure Custom Vision](https://img.shields.io/badge/Azure-Custom%20Vision-0078D4.svg?logo=microsoftazure&logoColor=white)](https://learn.microsoft.com/azure/ai-services/custom-vision-service/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Why this exists

Azure Custom Vision is great for quickly training an object detector, but getting a real
dataset *into* it is painful: the portal wants you to draw boxes by hand, and the SDK
speaks its own normalized-region format — not the COCO JSON that tools like Roboflow,
CVAT, or `pycocotools` export.

This script bridges that gap. Point it at a COCO dataset and it handles the whole upload:
project creation, COCO → Custom Vision coordinate conversion, automatic tag creation, and
resilient batched uploads with a progress bar.

## ✨ Features

- 🔄 **COCO → Custom Vision conversion** — normalizes COCO `[x, y, w, h]` boxes automatically.
- 🏷️ **Automatic tags** — creates a Custom Vision tag for every COCO category.
- 📦 **Batched & resilient** — uploads in configurable batches with retry/back-off and per-image status reporting.
- 🗂️ **Multi-split aware** — picks up `_annotations.coco.json` in the dataset root and in `train/`, `valid/`, `test/`.
- 📊 **Progress bar + summary** — `tqdm` progress and an end-of-run upload report.
- 🔒 **No secrets in code** — credentials live in a gitignored `config.ini`.

## ⚙️ How it works

```
   COCO dataset (_annotations.coco.json + images)
                    │
                    ▼
   ┌─────────────────────────────────────────────┐
   │  upload_dataset_to_custom_vision.py          │
   │   1. create object-detection project         │
   │   2. create a tag per COCO category          │
   │   3. convert COCO bboxes → normalized regions │
   │   4. upload images + regions in batches       │
   └─────────────────────────────────────────────┘
                    │
                    ▼
        Azure Custom Vision project (ready to train)
```

## ✅ Prerequisites

- An **Azure Custom Vision** resource (training resource; a prediction resource is optional).
- **Python 3.8+**.
- A dataset in **COCO format** (e.g. exported from Roboflow as "COCO").

## ⚡ Quickstart

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Configure credentials

```bash
cp config.example.ini config.ini   # then fill in ENDPOINT and training_key
```

```ini
[CustomVision]
ENDPOINT = https://<your-resource-name>.cognitiveservices.azure.com/
training_key = <your-training-key>
```

> `ENDPOINT` and `training_key` come from your Custom Vision **training** resource in the
> Azure portal. `prediction_key` / `prediction_resource_id` are optional — uploading
> doesn't need them.

### 3. Upload

```bash
python upload_dataset_to_custom_vision.py --data ./my-dataset --name my-project
```

## 🗂️ Expected dataset layout

The script looks for `_annotations.coco.json` (Roboflow's COCO export naming) in the
dataset root and/or split subfolders:

```text
my-dataset/
├── _annotations.coco.json        # (single-folder layout)
└── *.jpg

# — or — split layout:
my-dataset/
├── train/
│   ├── _annotations.coco.json
│   └── *.jpg
├── valid/
│   ├── _annotations.coco.json
│   └── *.jpg
└── test/
    ├── _annotations.coco.json
    └── *.jpg
```

## 🔧 Usage

```text
python upload_dataset_to_custom_vision.py --data <path> [options]

  --data         Path to the dataset folder (required)
  --name         Custom Vision project name (random UUID if omitted)
  --config       Path to the config file (default: config.ini)
  --batch_size   Images per upload batch (default: 64)
```

Examples:

```bash
# Upload into a named project
python upload_dataset_to_custom_vision.py --data ./traffic-signs --name traffic-signs

# Smaller batches (e.g. large images / rate limits)
python upload_dataset_to_custom_vision.py --data ./traffic-signs --batch_size 32
```

## 🛠️ Troubleshooting

- **`Error loading configuration`** — copy `config.example.ini` to `config.ini` and fill in your keys.
- **No annotation files found** — make sure each folder contains `_annotations.coco.json` (re-export from Roboflow as **COCO** if needed).
- **Auth / 401 errors** — confirm you used the **training** resource's endpoint + key (not the prediction resource).
- **Batch upload failures** — Custom Vision limits the number of images/tags per project; lower `--batch_size` and check your resource tier/quota.

## 🔒 Security

`config.ini` (your endpoint, training key, prediction key, and subscription/resource IDs)
is **gitignored** and provided only as `config.example.ini`. Never commit real keys.

## 📄 License

Released under the [MIT License](LICENSE).
