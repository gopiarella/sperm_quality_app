# Sperm Quality Analysis

FastAPI application for processing uploaded videos with the models in `sperm_pipeline/`. It generates annotated videos and JSON/CSV analysis files.

## Requirements

- Python 3.10 or 3.11 (recommended)
- PyTorch and matching torchvision wheels for the target CPU/CUDA runtime
- The three trained model files: `detection_best.pt`, `maskrcnn_sperm_latest.pth`, and `HNT_best.pt`
- Enough memory and disk for inference and uploaded/generated videos

The model weights are not included in a deployable source image. Mount them read-only and configure their paths.

## Install and run

Create an isolated environment, install the matching PyTorch/torchvision build first using the [official selector](https://pytorch.org/get-started/locally/), then install the application requirements:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install torch and torchvision for this machine from the official PyTorch selector.
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set a unique `APP_AUTH_PASSWORD` with at least 16 characters. Keep that file private. Start one worker:

```powershell
uvicorn fastapi_app:app --env-file .env --host 127.0.0.1 --port 5002
```

Open `http://127.0.0.1:5002`. The browser prompts for the configured username and password. For a deployment, bind Uvicorn to a private interface and put it behind a TLS reverse proxy. Never expose the app directly to the internet.

## Docker deployment

The included Dockerfile builds a CPU-only Python 3.11 image with PyTorch 2.8.0 and torchvision 0.23.0. Model weights are deliberately excluded from the image; mount a host directory containing the three model files at `/models`. The container runs as an unprivileged user, listens on port 5002, and has a `/healthz` Docker health check. The PyTorch/torchvision pair follows the [official version installation matrix](https://pytorch.org/get-started/previous-versions/).

Build the image:

```sh
docker build -t sperm-quality-app:local .
```

Create a private `.env` from `.env.example` and set a unique password. Start the container with a read-only model mount and persistent data volume (replace the model directory with its absolute host path):

```sh
docker run --detach --name sperm-quality-app \
  --env-file .env \
  --publish 127.0.0.1:5002:5002 \
  --mount type=bind,source=/absolute/path/to/models,target=/models,readonly \
  --mount type=volume,source=sperm-quality-data,target=/data \
  --env DETECTION_MODEL_PATH=/models/detection_best.pt \
  --env MASKRCNN_MODEL_PATH=/models/maskrcnn_sperm_latest.pth \
  --env HNK_MODEL_PATH=/models/HNT_best.pt \
  --env UPLOAD_DIR=/data/uploads \
  --env OUTPUT_DIR=/data/outputs \
  --env YOLO_CONFIG_DIR=/data/ultralytics \
  sperm-quality-app:local
```

The example publishes only to the local host so a TLS reverse proxy can reach it. Keep the proxy and Docker host network private, and configure the proxy's upload-size limit and timeout as well. The container image includes CPU PyTorch; CUDA deployment needs a separately built image and host/runtime configuration matched to the target GPU.

## GitHub Actions deployment to EC2

`.github/workflows/deploy-ec2.yml` builds the image on pushes to `main` (or when manually started), pushes it to ECR under the commit SHA, then deploys that exact image to EC2 through AWS Systems Manager Run Command. It does not use SSH or require EC2 host/key details. Change the workflow branch if your default branch is named differently.

Add these as GitHub repository **Actions secrets**:

| Secret | Value |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | IAM access key for the GitHub Actions image publisher |
| `AWS_SECRET_ACCESS_KEY` | Matching IAM secret access key |
| `AWS_REGION` | ECR region, such as `ap-south-1` |
| `ECR_REPOSITORY` | Existing ECR repository name |

Give the GitHub IAM principal permission to push only to the target ECR repository, plus `ecr:GetAuthorizationToken`, `ssm:SendCommand` for `AWS-RunShellScript` on the tagged instance, and `ssm:ListCommandInvocations` for deployment status. Give the EC2 instance an IAM role with `AmazonSSMManagedInstanceCore` and permission to pull from that ECR repository; the workflow does not copy AWS keys to the instance. Keep the EC2 instance registered and online as an SSM managed node.

Tag the one deployment instance with `Application=sperm-quality-app`. The workflow uses that tag to find the target and stops if AWS reports anything other than one target. Ensure the SSM Agent can reach Systems Manager endpoints. No inbound SSH access is required for deployments.

Before the first deployment, install Docker and AWS CLI on the EC2 instance and prepare `/opt/sperm-quality-app/` with:

- `.env` containing `APP_AUTH_USERNAME`, a unique `APP_AUTH_PASSWORD` (16+ characters), and any deployment-specific settings.
- `models/` containing `detection_best.pt`, `maskrcnn_sperm_latest.pth`, and `HNT_best.pt`.
- A writable `data/` directory owned by UID 10001 (the container user).

The workflow binds the app to `127.0.0.1:5002` on EC2, mounts model files read-only, and keeps data under `data/`. Put a TLS reverse proxy on the instance or in its private network and configure it to forward to that loopback port. The workflow waits for the container health check and restores the previous container if deployment fails.

## Configuration

All settings are read from environment variables; `--env-file .env` loads the local configuration. Relative paths resolve from the project directory.

- `APP_AUTH_USERNAME`, `APP_AUTH_PASSWORD`: required HTTP Basic credentials. Use a unique long password and HTTPS in deployment. `/healthz` is intentionally unauthenticated for private readiness probes.
- `DETECTION_MODEL_PATH`, `MASKRCNN_MODEL_PATH`, `HNK_MODEL_PATH`: model paths; the HNK setting points to the provided `HNT_best.pt` by default.
- `DEVICE`: `cpu` or `cuda`; use CUDA only with compatible PyTorch wheels and hardware.
- `UPLOAD_DIR`, `OUTPUT_DIR`: writable directories for sensitive input and output data.
- `MAX_UPLOAD_MB`: upload limit (default 500). Also configure the reverse proxy body-size limit and request timeout.
- `CORS_ORIGINS`: comma-separated trusted origins; leave blank when serving the UI and API from the same origin.

The app refuses to start without credentials and a sufficiently long password. `/healthz` returns 200 only after the required models load; otherwise it returns 503. Keep this endpoint reachable only from trusted health checks.

## Production operations

- Run exactly one Uvicorn worker and one app instance. The inference pipeline is shared and accepts one analysis at a time. Jobs and progress are in memory and disappear on restart.
- Terminate TLS at a trusted reverse proxy, require HTTPS, and restrict network access to that proxy. Add proxy-level request limits and timeouts.
- Mount model files read-only. Mount upload/output storage with restricted access, capacity monitoring, backups as appropriate, and a retention/deletion policy. These files can contain sensitive health data.
- Provide sufficient RAM/VRAM and disk space; CPU inference can be slow. Monitor logs, memory, GPU use, and disk usage. Configure restart-on-failure and private `/healthz` readiness probes.
- The app is an analysis aid, not a validated diagnostic device. Have qualified domain experts validate model behavior and any clinical claims.

## API

- `POST /process` accepts a multipart video field named `video` (`mp4`, `avi`, `mov`, or `mkv`) and returns a job ID.
- `GET /progress/{job_id}` and `GET /progress_stream/{job_id}` report job progress.
- `GET /results/{job_id}` returns result metadata and download paths after completion.
- `GET /outputs/{job_id}/{path}` serves generated files.
- `GET /healthz` reports readiness.

All endpoints except `/healthz` require HTTP Basic authentication.

## Command-line analysis

Set the same model and device variables in the environment, then run:

```powershell
python run_analysis.py input.mp4
```

The command-line pipeline also requires the same three model files.
