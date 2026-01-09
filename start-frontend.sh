#!/bin/bash

# AI Mockup Generator - Frontend Startup Script

cd "$(dirname "$0")/frontend"

echo ""
echo "=========================================="
echo "  AI Mockup Generator Frontend"
echo "  Starting simple HTTP server..."
echo "  Open: http://localhost:5500"
echo "=========================================="
echo ""

# Use Python's built-in HTTP server
python3 -m http.server 5500
