# Dataset Documentation

## Datasets Used

### DIV2K
- **Purpose:** Super-resolution training and evaluation
- **Source:** https://data.vision.ee.ethz.ch/cvl/DIV2K/
- **License:** Creative Commons (CC BY-NC-SA 4.0)
- **Content:** 800 high-quality 2K resolution training images, 100 validation images
- **Usage:** Low-resolution versions generated via bicubic downsampling

### DUTS
- **Purpose:** Foreground/background segmentation training
- **Source:** http://saliencydetection.net/duts/
- **License:** Academic use
- **Content:** 10,403 training images + 5,019 test images with binary masks
- **Usage:** Paired image-mask training for U-Net

### BSD500
- **Purpose:** Natural image processing benchmarks
- **Source:** https://www.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html
- **License:** Academic use
- **Content:** 500 natural images with segmentation boundaries

### SIDD
- **Purpose:** Image denoising with realistic noise
- **Source:** https://www.eecs.yorku.ca/~kamel/sidd/
- **License:** Academic use
- **Content:** Real noisy-clean image pairs from various cameras

### COCO
- **Purpose:** Object and segmentation annotations
- **Source:** https://cocodataset.org/
- **License:** Creative Commons (CC BY 4.0)
- **Content:** 330K images with segmentation masks

## Data Preparation Pipeline

### Segmentation Dataset
1. Download DUTS dataset (or equivalent) to `data/raw/duts/`
   - `data/raw/duts/images/` — RGB images
   - `data/raw/duts/masks/` — Binary masks (0=background, 255=foreground)
2. Run preparation script:
   ```bash
   python scripts/prepare_dataset.py --raw_dir ../data/raw/duts --output_dir ../data/processed
   ```
3. Output splits to `data/processed/{train,validation,test}/`

### Super-Resolution Dataset
1. Download DIV2K to `data/raw/div2k/`
2. Generate LR versions using bicubic downsampling
3. Organize into `data/processed/{train,test}/{hr,lr}/`

## Data Integrity

- Training, validation, and test sets are kept strictly separate
- No data leakage between splits
- Random seed (42) used for reproducible splits
- Augmentation applied only during training, not validation/test

## Attribution

All datasets retain their original licenses and attributions. This project uses datasets for academic research and educational purposes only.
