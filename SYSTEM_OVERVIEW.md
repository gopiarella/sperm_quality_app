# System overview

The application has two entry points:

- `fastapi_app.py` serves the browser UI, accepts video uploads, runs a background analysis thread, reports progress, and exposes generated files.
- `run_analysis.py` runs the same analysis pipeline from the command line.

The `sperm_pipeline` package composes detection, tracking, segmentation, morphology, and motility modules. The web service requires HTTP Basic credentials, loads one pipeline per process, and accepts one analysis at a time. Its job state is in memory, so the current service should run as a single instance and single worker. See [README.md](README.md) for setup, configuration, deployment boundaries, and security requirements.

Analysis output is generated in the configured output directory. Uploaded input videos are stored separately in the configured upload directory. Configure storage access and retention to match your privacy and operational requirements.
