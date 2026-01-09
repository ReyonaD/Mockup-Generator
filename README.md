# AI Mockup Generator

Generate realistic product mockups by placing designs on blank garment images using AI-powered image processing.

## Features

- Upload blank product images (t-shirts, hoodies, sweatshirts, tank tops)
- Upload design files (PNG, JPG with transparency support)
- Automatic garment detection and print area identification
- Realistic design placement with fabric texture blending
- Batch processing support
- Web-based interface

## Project Structure

```
Mockup Generator/
├── blanks/           # Place blank product images here
├── designs/          # Place design files here
├── results/          # Generated mockups appear here
├── backend/          # Python FastAPI server
│   ├── main.py       # API endpoints
│   ├── mockup_generator.py  # AI processing logic
│   └── requirements.txt
├── frontend/         # Web interface
│   └── index.html
├── memory-bank/      # Project documentation
├── start-backend.sh  # Backend startup script
├── start-frontend.sh # Frontend startup script
└── README.md
```

## Quick Start

### 1. Start the Backend

```bash
./start-backend.sh
```

This will:
- Create a Python virtual environment (first run)
- Install dependencies
- Start the API server at http://localhost:8000

### 2. Start the Frontend

In a new terminal:

```bash
./start-frontend.sh
```

This will start a web server at http://localhost:3000

### 3. Open the Application

Open http://localhost:3000 in your browser.

## Usage

1. **Upload Blanks**: Drag and drop blank product images into the "Blank Products" section
2. **Upload Designs**: Drag and drop your designs into the "Designs" section
3. **Select**: Click on a blank and a design to select them
4. **Generate**: Click "Generate Mockup" to create your mockup
5. **Download**: Click on the result to preview and download

## API Endpoints

- `GET /api/blanks` - List blank products
- `POST /api/blanks` - Upload a blank product
- `DELETE /api/blanks/{filename}` - Delete a blank
- `GET /api/designs` - List designs
- `POST /api/designs` - Upload a design
- `DELETE /api/designs/{filename}` - Delete a design
- `GET /api/results` - List generated mockups
- `POST /api/generate` - Generate a mockup
- `GET /api/generate/{job_id}/status` - Check generation status
- `GET /api/health` - Health check

API documentation available at http://localhost:8000/docs

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (recommended)
- ~8GB disk space for AI models (first run)

## Supported Formats

**Blanks**: PNG, JPG, JPEG, WEBP
**Designs**: PNG (with transparency), JPG, JPEG, WEBP, SVG

## How It Works

1. **Garment Detection**: Analyzes the blank image to detect the garment boundaries
2. **Print Area Identification**: Determines the optimal area for design placement
3. **Displacement Mapping**: Creates a texture map to follow fabric folds and wrinkles
4. **Design Warping**: Warps the design to match the fabric contours
5. **Blending**: Applies multiply blend mode for realistic integration

## Troubleshooting

**Backend won't start**: Ensure Python 3.10+ is installed and CUDA is available for GPU acceleration.

**No GPU detected**: The system will fall back to CPU processing, which is slower.

**Frontend can't connect**: Make sure the backend is running on port 8000.
