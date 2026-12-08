# User Manual

## Getting Started

1. Start the backend server:
   ```bash
   cd backend
   python -m uvicorn app.main:app --reload
   ```

2. Start the frontend:
   ```bash
   cd frontend
   npm run dev
   ```

3. Open `http://localhost:5173` in your browser.

## Dashboard

The dashboard provides an overview of the system:
- System health and device status
- Quick access to all tools
- Recent processing activity
- Project information

## Image Enhancement (SwinIR)

1. Navigate to **Enhancement** from the sidebar
2. Upload an image (drag & drop or click to browse)
   - Supported formats: JPG, PNG, WEBP
   - Maximum size: 20 MB
3. Select an enhancement operation:
   - **Super-Resolution**: Upscale image by 2x or 4x
   - **Denoise**: Remove Gaussian noise
   - **Restore**: Remove JPEG compression artifacts
4. Adjust parameters (scale for SR, noise level for denoise)
5. Click **Enhance Image**
6. View the before/after comparison slider
7. Download the result

Note: Each operation requires the corresponding SwinIR checkpoint to be present in `models/checkpoints/`.

## Background Removal (U-Net)

1. Navigate to **Background Removal**
2. Upload an image
3. Adjust the mask threshold (lower = more foreground, higher = more selective)
4. Toggle edge refinement for smoother alpha edges
5. Click **Remove Background**
6. View the transparent PNG result and segmentation mask
7. Download either the transparent PNG or the mask

Note: Accurate segmentation requires a trained U-Net checkpoint.

## AI Background Editor (Stable Diffusion)

1. Navigate to **AI Background Editor**
2. Upload an image
3. Enter a text prompt describing the desired background
   - Example: "Replace the background with a modern office"
4. (Optional) Enter a negative prompt
5. Adjust generation settings (steps, guidance scale, seed)
6. Click **Generate Background**
7. Wait for the async job to complete (progress shown)
8. Download the result

Note: Stable Diffusion must be enabled in the backend `.env` file (`SD_ENABLE=True`). CPU inference is slow.

## Complete Workflow

1. Navigate to **Complete Workflow**
2. Upload an image
3. Select which steps to include:
   - Enhancement (SwinIR)
   - Segmentation (U-Net)
   - Background editing (Stable Diffusion)
4. Configure parameters for each selected step
5. Click **Run Pipeline**
6. Download the final output

## Processing History

- All operations are recorded in the database
- View history from the **History** page
- Each record shows: operation, model, duration, status
- Download previous outputs or delete records

## Model Information

- View current status of all AI models
- See which models are loaded and on what device
- Read architecture descriptions

## Settings

- Check backend connection status
- View compute device and CUDA availability
- Review configuration options
- See storage paths

## Supported File Formats

| Format | Upload | Download | Notes |
|--------|--------|----------|-------|
| JPG    | Yes    | Yes      | No transparency |
| PNG    | Yes    | Yes      | Supports transparency |
| WEBP   | Yes    | Yes      | |
