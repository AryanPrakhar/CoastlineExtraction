# CoastlineExtraction Codebase Overview

## Project Purpose

**Automated Coastline Extraction for Erosion Modeling in Alaska** - This is a comprehensive geospatial data processing and machine learning pipeline designed to enhance coastline extraction accuracy for erosion monitoring in Deering, Alaska. The project uses high-resolution Planet satellite imagery (3-meter resolution) to create ground truth training data for the DeepWaterMap algorithm, a deep convolutional neural network originally trained on 30-meter Landsat data.

### Key Innovation
- Implements a **sliding window approach with Otsu thresholding** for NDWI (Normalized Difference Water Index) classification
- Dynamically adjusts thresholds over localized image regions instead of using single global threshold
- Generates labeled training data to retrain DeepWaterMap for higher-resolution accuracy

---

## Project Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PIPELINE WORKFLOW                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Raw Data (Planet Labs/USGS)                                    │
│    ↓                                                              │
│  1. BATCH PROCESSING & ALIGNMENT                                │
│     - batchprocess.py: Organize data by date, merge rasters    │
│     - snap_tools.py, process_snap_data.py: SNAP integration    │
│                                                                   │
│  2. GEOREFERENCE & ALIGNMENT                                    │
│     - data_preprocessing/georeference.py: Add georeferencing   │
│     - data_preprocessing/batch_align.py: Co-register images    │
│                                                                   │
│  3. LABEL GENERATION                                            │
│     - ndwi_labels.py: Generate NDWI with sliding window approach│
│     - gsw_monthly_labels.py: Generate labels from GSW data     │
│                                                                   │
│  4. TILE CREATION & MASKING                                     │
│     - data_preprocessing/tile_images.py: Split into 512x512 tiles│
│     - data_preprocessing/create_masks.py: Generate mask bands   │
│     - data_preprocessing/add_mask_band.py: Incorporate masks    │
│                                                                   │
│  5. DATA AUGMENTATION                                           │
│     - data_preprocessing/augment_tiles.py: 8x augmentation      │
│       (rotations 90°, 180°, 270° + flips)                       │
│                                                                   │
│  6. MODEL TRAINING & PREDICTION                                 │
│     - training_pipeline/train_unet.py: Train U-Net segmentation │
│     - training_pipeline/predict.py: Generate predictions        │
│                                                                   │
│  7. EVALUATION & OUTPUT                                         │
│     - rmse.py: Root Mean Square Error calculation              │
│     - plotfiles.py: Visualization and plotting                  │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Directory Structure & Components
 
### Root-Level Scripts (Main Pipeline)

| File | Purpose |
|------|---------|
| **batchprocess.py** | Batch processes satellite files by date/time; groups and merges raster patches |
| **ndwi_labels.py** | Generates NDWI labels using sliding window + Otsu thresholding approach (core algorithm) |
| **gsw_monthly_labels.py** | Generates labels from Global Surface Water monthly data |
| **label_inputs.py** | Processes label inputs and prepares them for model training |
| **rmse.py** | Calculates RMSE between predicted and ground truth coastlines |
| **plotfiles.py** | Creates visualizations of satellite data and processing results |
| **process_snap_data.py** | Integrates SNAP (ESA Sentinel processing tool) workflows |
| **snap_tools.py** | Helper functions for SNAP command-line tool integration |
| **DeeringAutoDownloadCode.py** | Automated download and processing of Deering, Alaska satellite data |
| **rastertools.py** | **Core geospatial processing library** with 800+ lines of utilities |
| **load_config.py** | Configuration system for managing file paths and parameters |

### Data Preprocessing Pipeline (`data_preprocessing/`)

| File | Purpose |
|------|---------|
| **georeference.py** | Adds coordinate reference system (CRS) info and georeferencing metadata |
| **batch_align.py** | Co-registers multiple satellite images using AROSICS (Automatic Image Registration) |
| **tile_images.py** | Splits large images into 512×512 overlapping tiles (50% overlap) |
| **create_masks.py** | Generates binary mask files from NDWI labels |
| **add_mask_band.py** | Adds mask as additional band to image tiles |
| **augment_tiles.py** | Data augmentation: Creates 8 versions per tile (original + 7 transformations) |

### Training Pipeline (`training_pipeline/`)

| File | Purpose |
|------|---------|
| **train_unet.py** | Main U-Net model training script for coastline segmentation |
| **predict.py** | Inference script for generating predictions on new satellite imagery |

### Utilities (`utils/`)

| File | Purpose |
|------|---------|
| **check_crs.py** | Validates and matches Coordinate Reference System (CRS) between data |
| **gis_tools.py** | General GIS utilities for geospatial operations |
| **rasterize_shapefile.py** | Converts vector shapefiles to raster format |
| **shapefile_generator.py** | Creates shapefiles from raster coastline data |
| **spatial_analysis.py** | Spatial data analysis utilities |

### Configuration

| File | Purpose |
|------|---------|
| **config_template.json** | Centralized configuration template with paths, parameters, and model settings |
| **load_config.py** | Loads config and provides helper functions for file path access |

### Data Directories

| Folder | Contents |
|--------|----------|
| **raw_data/** | Original satellite imagery (Planet Labs, USGS data) |
| **sample_data/PlanetLabs/** | Sample Planet Labs satellite images for testing |
| **ground_truth/** | USGS coastline shapefiles and reference rasters |
| **USGS_Coastlines/** | USGS coastline vector data (shapefiles) for Deering, Alaska |
| **processed_data/** | Output directory for all processing stages |
| **result_ndwi_labels/** | NDWI classification results and generated shapefiles |

---

## Key Data Processing Workflows

### 1. **NDWI Labeling Workflow** (`ndwi_labels.py`)

The core innovation in this project uses a **sliding window approach** for better coastline extraction:

```
Step 1: Read green and NIR bands from satellite image
Step 2: Calculate NDWI = (NIR - GREEN) / (NIR + GREEN)
Step 3: Apply Gaussian blurring (optional, default: 9×9 kernel)
Step 4: Load transect points (from shapefile)
Step 5: For each point, create circular buffer (sliding window, ksize=100 pixels)
Step 6: Within each window:
        - Calculate local Otsu threshold
        - Apply adaptive thresholding to isolate water
        - Create binary classification (water vs. non-water)
Step 7: Apply majority voting across overlapping windows
Step 8: Concatenate with NDWI classified regions (unlabeled parts)
Step 9: Generate output shapefile with coastline contours
```

**Key Parameters:**
- `KSIZE_BLUR = (9, 9)`: Gaussian blur kernel size
- `SIGMA_X/Y = 6`: Blur standard deviation
- `MAJORITY_THRESHOLD = 0.55`: Voting threshold for water classification
- `ksize = 100`: Sliding window buffer size (pixels)

### 2. **Data Augmentation Workflow** (`augment_tiles.py`)

Creates 8 versions of each tile for training data robustness:

```
Original Tile (1)
    ├── Rotation 90° (2)
    ├── Rotation 180° (3)
    ├── Rotation 270° (4)
    ├── Horizontal Flip (5)
    ├── Flip + 90° rotation (6)
    ├── Flip + 180° rotation (7)
    └── Flip + 270° rotation (8)
```

### 3. **Image Tiling & Preprocessing** (`tile_images.py`)

```
Large Image (e.g., 2000×2000 pixels)
    ↓
Split into 512×512 tiles with 50% overlap
    ↓
Save as: image_name_01-of-NN.tif through image_name_NN-of-NN.tif
    ↓
Create corresponding masks: image_name_concatenated_ndwi_mask_01-of-NN.tif
```

### 4. **Model Training Pipeline** (`train_unet.py`)

```
Input: Tiled images + corresponding masks
    ├── Load configuration (batch size, epochs, learning rate)
    ├── Create SegmentationDataset with automatic image-mask pairing
    ├── Split data (80% train, 20% validation)
    ├── Initialize U-Net model with PyTorch
    ├── Train for N epochs with:
    │   - Loss: CrossEntropyloss
    │   - Optimizer: Adam
    │   - Learning rate: 1e-4 (configurable)
    ├── Validate on held-out test set
    └── Save trained model to: training_pipeline/unet_model.pth
```

---

## Key Dependencies & Technologies

### Core Libraries
- **rasterio / GDAL**: Geospatial raster data I/O
- **GeoPandas / Fiona**: Vector data (shapefiles) processing
- **NumPy / SciPy**: Numerical computing and image processing
- **OpenCV (cv2)**: Computer vision and image transformations
- **scikit-image**: Advanced image processing algorithms
- **shapely**: Geometric operations on vector data
- **AROSICS**: Automatic image co-registration

### Deep Learning
- **PyTorch**: Neural network training and inference
- **torchvision**: Pre-built model architectures and transforms

### Utilities
- **Matplotlib / Pillow**: Data visualization
- **tqdm**: Progress bars
- **flopy**: Hydrogeological modeling integration

---

## Configuration System

### Configuration File Structure (`config_template.json`)

```json
{
  "data_dir": "data",
  "image_folder": "sample_data/PlanetLabs",
  "image_files": [...],
  "raw_data_folder": "raw_data",
  "raw_data_files": [...],
  "shapefile_folder": "USGS_Coastlines",
  "shapefiles": [...],
  "ground_truth_folder": "ground_truth",
  "processed_data_folder": "processed_data",
  "training": {
    "model_save_path": "training_pipeline/unet_model.pth",
    "batch_size": 8,
    "epochs": 30,
    "learning_rate": 1e-4,
    "image_size": [256, 256],
    "train_split": 0.8,
    "device": "auto"
  }
}
```

### Usage
```python
from load_config import load_config, get_image_path, get_shapefile_path

config = load_config()
image_path = get_image_path(config, 0)        # First image
shapefile_path = get_shapefile_path(config, 0) # First shapefile
```

---

## Input/Output Data Formats

### Input Data Types
- **Satellite Images**: GeoTIFF (.tif) with 4+ bands (BGRN, RGB)
- **Vector Data**: Shapefiles (.shp + .dbf, .shx, .prj, .cpg)
- **Ground Truth**: Reference coastline shapefiles and NDWI rasters

### Output Data Types
- **Processed Rasters**: GeoTIFF with georeferencing metadata
- **Labeled Data**: Binary masks and NDWI classifications
- **Predictions**: Segmentation output and coastline vectors
- **Trained Model**: PyTorch checkpoint (.pth)

---

## Data Flow Example: Processing Single Image

```
1. Input: 268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif
                              ↓
2. Georeference → Add CRS/projection metadata
                              ↓
3. Batch Align → Co-register with reference images using AROSICS
                              ↓
4. NDWI Labeling → Generate labels using sliding window + Otsu approach
                              ↓
5. Tile Images → Create 512×512 overlapping tiles (50% overlap)
                              ↓
6. Create Masks → Generate binary masks from NDWI classification
                              ↓
7. Add Mask Band → Incorporate masks into image tiles
                              ↓
8. Data Augmentation → Create 8 versions per tile (7x augmented)
                              ↓
9. Model Training → Train/finetune U-Net on augmented data
                              ↓
10. Prediction → Generate coastline predictions on new data
                              ↓
11. Evaluation → Calculate RMSE, compare with ground truth
                              ↓
12. Output: Classified coastline shapefiles + raster predictions
```

---

## Notable Code Patterns

### 1. Configuration-Driven Design
- All paths and parameters configured in single JSON file
- `load_config.py` provides clean API for accessing paths
- Enables easy environment portability

### 2. Geospatial Data Management
- Consistent CRS checking/validation across workflows
- Proper transform/projection metadata handling
- Shapefile generation from raster results

### 3. Data Augmentation Strategy
- 8x augmentation (includes rotations + flips)
- Applied uniformly to both images and masks
- Improves training data robustness

### 4. Sliding Window Processing
- Adaptive threshold calculation for NDWI
- Majority voting across overlapping windows
- Better handles local variations in water detection

### 5. PyTorch Integration
- Standard SegmentationDataset class
- Automatic image-mask pairing via naming convention
- Configurable training parameters (batch size, epochs, LR)

---

## Project Development Workflow

### Typical Use Case

```bash
# 1. Set up environment
python -m venv coastline_env
source coastline_env/bin/activate
pip install -r requirements.txt

# 2. Configure project
cp config_template.json config.json
# Edit config.json with your paths

# 3. Process raw satellite data
python process_snap_data.py              # SNAP preprocessing
python batchprocess.py                   # Organize by date

# 4. Generate labels (NDWI)
python ndwi_labels.py                    # Sliding window approach

# 5. Prepare training data
python data_preprocessing/georeference.py # Add georeferencing
python data_preprocessing/batch_align.py  # Co-register images
python data_preprocessing/tile_images.py  # Create tiles
python data_preprocessing/create_masks.py # Generate masks
python data_preprocessing/augment_tiles.py # Data augmentation

# 6. Train model
python training_pipeline/train_unet.py   # Train U-Net

# 7. Make predictions
python training_pipeline/predict.py      # Generate predictions

# 8. Evaluate results
python rmse.py                           # Calculate error metrics
python plotfiles.py                      # Visualize results
```

---

## Key Research Context

This project was developed as part of **Google Summer of Code (GSoC)** with reports documenting progress:
- `GSoC_Reports/GSoC-2024-Final-Report/`
- `GSoC_Reports/GSoC-2025-Final-Report/`

The work builds upon:
- **DeepWaterMap Algorithm**: Original CNN trained on Landsat-8 data
- **NDWI Index**: Standard remote sensing method for water body detection
- **Otsu Thresholding**: Adaptive threshold calculation technique
- **AROSICS**: Automatic image co-registration for multi-temporal data

---

## Summary

This is a **production-grade geospatial ML pipeline** that combines:
- ✅ Sophisticated remote sensing techniques (sliding window NDWI)
- ✅ Robust data preprocessing (alignment, tiling, augmentation)
- ✅ Modern deep learning (PyTorch U-Net architecture)
- ✅ Comprehensive configuration management
- ✅ Real-world climate/erosion monitoring application

The codebase is well-organized, modular, and designed for extensibility to handle various satellite data sources and geographic regions.
