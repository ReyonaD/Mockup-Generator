"""
AI Mockup Generator - Backend Server
FastAPI application for managing product blanks, designs, and generating mockups.
"""

import os
import uuid
import asyncio
import zipfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mockup_generator import MockupGenerator

# Base paths
BASE_DIR = Path(__file__).parent.parent
BLANKS_DIR = BASE_DIR / "blanks"
DESIGNS_DIR = BASE_DIR / "designs"
RESULTS_DIR = BASE_DIR / "results"

# Ensure directories exist
BLANKS_DIR.mkdir(exist_ok=True)
DESIGNS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Global mockup generator instance
mockup_gen: Optional[MockupGenerator] = None

# Job tracking
jobs = {}
batch_jobs = {}


class JobStatus(BaseModel):
    job_id: str
    status: str  # pending, processing, completed, failed
    progress: int
    result_path: Optional[str] = None
    error: Optional[str] = None


class BatchJobStatus(BaseModel):
    batch_id: str
    status: str  # pending, processing, completed, failed
    total: int
    completed: int
    progress: int
    current_design: Optional[str] = None
    current_blank: Optional[str] = None
    zip_path: Optional[str] = None
    error: Optional[str] = None


class GenerateRequest(BaseModel):
    blank_filename: str
    design_filename: str


class GenerateAllRequest(BaseModel):
    blank_filenames: Optional[List[str]] = None  # If None, use all blanks
    design_filenames: Optional[List[str]] = None  # If None, use all designs


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    global mockup_gen
    print("Initializing Mockup Generator...")
    mockup_gen = MockupGenerator()
    print("Mockup Generator ready!")
    yield
    print("Shutting down...")


app = FastAPI(
    title="AI Mockup Generator",
    description="Generate realistic product mockups with AI",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://localhost:5500", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/files/blanks", StaticFiles(directory=str(BLANKS_DIR)), name="blanks")
app.mount("/files/designs", StaticFiles(directory=str(DESIGNS_DIR)), name="designs")
app.mount("/files/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


def get_file_info(filepath: Path, category: str) -> dict:
    """Get file information for API response."""
    stat = filepath.stat()
    return {
        "filename": filepath.name,
        "path": f"/files/{category}/{filepath.name}",
        "size": stat.st_size,
        "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


# ==================== Blanks Endpoints ====================

@app.get("/api/blanks")
async def list_blanks():
    """List all blank product images."""
    blanks = []
    for f in BLANKS_DIR.iterdir():
        if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]:
            blanks.append(get_file_info(f, "blanks"))
    return {"blanks": sorted(blanks, key=lambda x: x["modified"], reverse=True)}


@app.post("/api/blanks")
async def upload_blank(file: UploadFile = File(...)):
    """Upload a new blank product image."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    # Validate file type
    ext = Path(file.filename).suffix.lower()
    if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        raise HTTPException(400, "Invalid file type. Supported: PNG, JPG, JPEG, WEBP")

    # Generate unique filename
    safe_name = "".join(c for c in Path(file.filename).stem if c.isalnum() or c in "-_")
    filename = f"{safe_name}_{uuid.uuid4().hex[:8]}{ext}"
    filepath = BLANKS_DIR / filename

    # Save file
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    return {"message": "Blank uploaded successfully", "file": get_file_info(filepath, "blanks")}


@app.delete("/api/blanks/{filename}")
async def delete_blank(filename: str):
    """Delete a blank product image."""
    filepath = BLANKS_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "File not found")
    filepath.unlink()
    return {"message": "Blank deleted successfully"}


# ==================== Designs Endpoints ====================

@app.get("/api/designs")
async def list_designs():
    """List all design files."""
    designs = []
    for f in DESIGNS_DIR.iterdir():
        if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp", ".svg"]:
            designs.append(get_file_info(f, "designs"))
    return {"designs": sorted(designs, key=lambda x: x["modified"], reverse=True)}


@app.post("/api/designs")
async def upload_design(file: UploadFile = File(...)):
    """Upload a new design file."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    # Validate file type
    ext = Path(file.filename).suffix.lower()
    if ext not in [".png", ".jpg", ".jpeg", ".webp", ".svg"]:
        raise HTTPException(400, "Invalid file type. Supported: PNG, JPG, JPEG, WEBP, SVG")

    # Generate unique filename
    safe_name = "".join(c for c in Path(file.filename).stem if c.isalnum() or c in "-_")
    filename = f"{safe_name}_{uuid.uuid4().hex[:8]}{ext}"
    filepath = DESIGNS_DIR / filename

    # Save file
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    return {"message": "Design uploaded successfully", "file": get_file_info(filepath, "designs")}


@app.delete("/api/designs/{filename}")
async def delete_design(filename: str):
    """Delete a design file."""
    filepath = DESIGNS_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "File not found")
    filepath.unlink()
    return {"message": "Design deleted successfully"}


# ==================== Results Endpoints ====================

@app.get("/api/results")
async def list_results():
    """List all generated mockups."""
    results = []
    for f in RESULTS_DIR.iterdir():
        if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]:
            results.append(get_file_info(f, "results"))
    return {"results": sorted(results, key=lambda x: x["modified"], reverse=True)}


@app.delete("/api/results/{filename}")
async def delete_result(filename: str):
    """Delete a generated mockup."""
    filepath = RESULTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "File not found")
    filepath.unlink()
    return {"message": "Result deleted successfully"}


@app.get("/api/results/{filename}/download")
async def download_result(filename: str):
    """Download a generated mockup."""
    filepath = RESULTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(filepath, filename=filename)


# ==================== Generation Endpoints ====================

async def process_mockup(job_id: str, blank_path: Path, design_path: Path):
    """Background task to generate mockup."""
    global mockup_gen

    try:
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["progress"] = 10

        # Generate unique output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        blank_name = blank_path.stem.rsplit("_", 1)[0]
        design_name = design_path.stem.rsplit("_", 1)[0]
        output_filename = f"{blank_name}_{design_name}_{timestamp}.png"
        output_path = RESULTS_DIR / output_filename

        jobs[job_id]["progress"] = 20

        # Generate mockup
        result_path = await asyncio.to_thread(
            mockup_gen.generate,
            str(blank_path),
            str(design_path),
            str(output_path)
        )

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["result_path"] = f"/files/results/{output_filename}"

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        print(f"Error generating mockup: {e}")


@app.post("/api/generate")
async def generate_mockup(request: GenerateRequest, background_tasks: BackgroundTasks):
    """Start mockup generation job."""
    blank_path = BLANKS_DIR / request.blank_filename
    design_path = DESIGNS_DIR / request.design_filename

    if not blank_path.exists():
        raise HTTPException(404, f"Blank not found: {request.blank_filename}")
    if not design_path.exists():
        raise HTTPException(404, f"Design not found: {request.design_filename}")

    # Create job
    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "progress": 0,
        "result_path": None,
        "error": None
    }

    # Start background processing
    background_tasks.add_task(process_mockup, job_id, blank_path, design_path)

    return {"job_id": job_id, "message": "Generation started"}


@app.get("/api/generate/{job_id}/status")
async def get_job_status(job_id: str):
    """Get status of a generation job."""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]


@app.post("/api/generate/batch")
async def generate_batch(
    blank_filenames: list[str],
    design_filenames: list[str],
    background_tasks: BackgroundTasks
):
    """Start batch mockup generation (all combinations)."""
    job_ids = []

    for blank_filename in blank_filenames:
        for design_filename in design_filenames:
            blank_path = BLANKS_DIR / blank_filename
            design_path = DESIGNS_DIR / design_filename

            if not blank_path.exists() or not design_path.exists():
                continue

            job_id = uuid.uuid4().hex
            jobs[job_id] = {
                "job_id": job_id,
                "status": "pending",
                "progress": 0,
                "result_path": None,
                "error": None
            }

            background_tasks.add_task(process_mockup, job_id, blank_path, design_path)
            job_ids.append(job_id)

    return {"job_ids": job_ids, "message": f"Started {len(job_ids)} generation jobs"}


async def process_batch_mockups(batch_id: str, blanks: List[Path], designs: List[Path]):
    """Background task to generate all mockup combinations organized by design folders."""
    global mockup_gen

    try:
        batch_jobs[batch_id]["status"] = "processing"

        # Create temporary directory for this batch
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_dir = RESULTS_DIR / f"batch_{timestamp}"
        batch_dir.mkdir(exist_ok=True)

        total = len(designs) * len(blanks)
        completed = 0

        # Process each design
        for design_path in designs:
            design_name = design_path.stem.rsplit("_", 1)[0]

            # Create folder for this design
            design_folder = batch_dir / design_name
            design_folder.mkdir(exist_ok=True)

            batch_jobs[batch_id]["current_design"] = design_name

            # Generate mockup for each blank with this design
            for blank_path in blanks:
                blank_name = blank_path.stem.rsplit("_", 1)[0]
                batch_jobs[batch_id]["current_blank"] = blank_name

                # Output filename: designName_blankName.png
                output_filename = f"{design_name}_{blank_name}.png"
                output_path = design_folder / output_filename

                try:
                    # Generate mockup
                    await asyncio.to_thread(
                        mockup_gen.generate,
                        str(blank_path),
                        str(design_path),
                        str(output_path)
                    )
                except Exception as e:
                    print(f"Error generating {output_filename}: {e}")

                completed += 1
                batch_jobs[batch_id]["completed"] = completed
                batch_jobs[batch_id]["progress"] = int((completed / total) * 100)

        # Create zip file
        zip_filename = f"mockups_{timestamp}.zip"
        zip_path = RESULTS_DIR / zip_filename

        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for design_folder in batch_dir.iterdir():
                if design_folder.is_dir():
                    for mockup_file in design_folder.iterdir():
                        # Add file with folder structure: design_name/mockup.png
                        arcname = f"{design_folder.name}/{mockup_file.name}"
                        zipf.write(mockup_file, arcname)

        # Clean up temporary folder (keep individual files too for browsing)
        # shutil.rmtree(batch_dir)  # Uncomment to remove individual folders

        batch_jobs[batch_id]["status"] = "completed"
        batch_jobs[batch_id]["progress"] = 100
        batch_jobs[batch_id]["zip_path"] = f"/files/results/{zip_filename}"
        batch_jobs[batch_id]["current_design"] = None
        batch_jobs[batch_id]["current_blank"] = None

    except Exception as e:
        batch_jobs[batch_id]["status"] = "failed"
        batch_jobs[batch_id]["error"] = str(e)
        print(f"Error in batch generation: {e}")


@app.post("/api/generate/all")
async def generate_all_mockups(request: GenerateAllRequest, background_tasks: BackgroundTasks):
    """Generate all mockup combinations and create a zip file organized by design folders."""

    # Get blanks
    if request.blank_filenames:
        blanks = [BLANKS_DIR / f for f in request.blank_filenames if (BLANKS_DIR / f).exists()]
    else:
        blanks = [f for f in BLANKS_DIR.iterdir() if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]]

    # Get designs
    if request.design_filenames:
        designs = [DESIGNS_DIR / f for f in request.design_filenames if (DESIGNS_DIR / f).exists()]
    else:
        designs = [f for f in DESIGNS_DIR.iterdir() if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp", ".svg"]]

    if not blanks:
        raise HTTPException(400, "No blank images found")
    if not designs:
        raise HTTPException(400, "No designs found")

    total = len(designs) * len(blanks)

    # Create batch job
    batch_id = uuid.uuid4().hex
    batch_jobs[batch_id] = {
        "batch_id": batch_id,
        "status": "pending",
        "total": total,
        "completed": 0,
        "progress": 0,
        "current_design": None,
        "current_blank": None,
        "zip_path": None,
        "error": None
    }

    # Start background processing
    background_tasks.add_task(process_batch_mockups, batch_id, blanks, designs)

    return {
        "batch_id": batch_id,
        "message": f"Started batch generation: {len(designs)} designs × {len(blanks)} blanks = {total} mockups"
    }


@app.get("/api/generate/all/{batch_id}/status")
async def get_batch_status(batch_id: str):
    """Get status of a batch generation job."""
    if batch_id not in batch_jobs:
        raise HTTPException(404, "Batch job not found")
    return batch_jobs[batch_id]


@app.get("/api/generate/all/{batch_id}/download")
async def download_batch_zip(batch_id: str):
    """Download the zip file for a completed batch job."""
    if batch_id not in batch_jobs:
        raise HTTPException(404, "Batch job not found")

    job = batch_jobs[batch_id]
    if job["status"] != "completed":
        raise HTTPException(400, "Batch job not completed yet")

    if not job["zip_path"]:
        raise HTTPException(404, "Zip file not found")

    # Extract filename from path
    zip_filename = job["zip_path"].split("/")[-1]
    zip_path = RESULTS_DIR / zip_filename

    if not zip_path.exists():
        raise HTTPException(404, "Zip file not found on disk")

    return FileResponse(zip_path, filename=zip_filename, media_type="application/zip")


# ==================== Health Check ====================

@app.get("/api/health")
async def health_check():
    """Check if the server and AI model are ready."""
    return {
        "status": "healthy",
        "ai_ready": mockup_gen is not None and mockup_gen.is_ready(),
        "directories": {
            "blanks": BLANKS_DIR.exists(),
            "designs": DESIGNS_DIR.exists(),
            "results": RESULTS_DIR.exists()
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
