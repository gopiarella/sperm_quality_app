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

`.github/workflows/deploy-ec2.yml` builds the image on pushes to `main` (or when manually started), pushes it to ECR under the commit SHA, then deploys through AWS Systems Manager Run Command. It discovers exactly one running EC2 instance tagged `Application=sperm-quality-app`, verifies that it is online in SSM, and sends the command to its verified instance ID. Change the workflow branch if your default branch is named differently.

Add these as GitHub repository **Actions secrets**:

| Secret | Value |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | IAM access key for the GitHub Actions image publisher |
| `AWS_SECRET_ACCESS_KEY` | Matching IAM secret access key |
| `AWS_REGION` | ECR region, such as `ap-south-1` |
| `ECR_REPOSITORY` | Existing ECR repository name |
| `DEPLOY_ASSETS_BUCKET` | Private S3 bucket name containing `.env` at its root and model weights under `models/` |

The workflow AWS identity needs permission to push to the target ECR repository and `ecr:GetAuthorizationToken`, plus `ec2:DescribeInstances`, `ssm:DescribeInstanceInformation`, `ssm:SendCommand`, and `ssm:ListCommandInvocations` for deployment. Scope Systems Manager command access to `AWS-RunShellScript` and the target instance where practical. The EC2 instance needs an instance profile with Systems Manager managed-node permissions, permission to pull from the ECR repository, and `s3:ListBucket`/`s3:GetObject` access limited to the deployment asset prefix. The workflow does not copy AWS credentials to EC2. The instance must be running, SSM Agent must be online, and the instance must have network access to Systems Manager, ECR, and S3. After the tag-based EC2 lookup and online preflight, the workflow targets the exact EC2 instance ID. See AWS docs for [Run Command instance ID targeting](https://docs.aws.amazon.com/systems-manager/latest/userguide/send-commands-multiple.html) and [managed node setup](https://docs.aws.amazon.com/systems-manager/latest/userguide/setup-instance-permissions.html).

No SSH key or inbound SSH rule is used by this workflow. Keep administrative access private and use Systems Manager Session Manager when interactive access is required.

Before the first deployment, install Docker and AWS CLI on the EC2 instance. For common Linux AMIs, run the matching Docker install command through SSM Run Command (`AWS-RunShellScript`):

```sh
# Amazon Linux 2023
sudo dnf install -y docker && sudo systemctl enable --now docker

# Amazon Linux 2
sudo amazon-linux-extras install docker -y && sudo systemctl enable --now docker

# Ubuntu or Debian
sudo apt-get update && sudo apt-get install -y docker.io && sudo systemctl enable --now docker
```

The EC2 instance role also needs ECR pull access. Add a policy like this to `SpermQualityEC2SSMRole`, replacing `<region>` and `<repository-name>` with the ECR region and `ECR_REPOSITORY` value:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ECRLogin",
      "Effect": "Allow",
      "Action": "ecr:GetAuthorizationToken",
      "Resource": "*"
    },
    {
      "Sid": "PullApplicationImage",
      "Effect": "Allow",
      "Action": [
        "ecr:BatchCheckLayerAvailability",
        "ecr:BatchGetImage",
        "ecr:GetDownloadUrlForLayer"
      ],
      "Resource": "arn:aws:ecr:<region>:054886547187:repository/<repository-name>"
    }
  ]
}
```

The deployment uses `docker login` and `docker pull` on the EC2 instance, so both Docker and these ECR permissions are required. AWS documents the ECR pull actions [here](https://docs.aws.amazon.com/AmazonECR/latest/userguide/ECR_on_ECS.html) and Docker installation for Amazon Linux [here](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-docker.html).

Next, upload deployment assets to a private S3 bucket. Block public access and use server-side encryption. Set its name in the `DEPLOY_ASSETS_BUCKET` GitHub Actions secret. From the project directory in PowerShell, upload the local private config and model files (replace `YOUR_PRIVATE_BUCKET`):

```powershell
aws s3 cp .env s3://YOUR_PRIVATE_BUCKET/.env --sse AES256
aws s3 cp detection_best.pt s3://YOUR_PRIVATE_BUCKET/models/detection_best.pt --sse AES256
aws s3 cp maskrcnn_sperm_latest.pth s3://YOUR_PRIVATE_BUCKET/models/maskrcnn_sperm_latest.pth --sse AES256
aws s3 cp HNT_best.pt s3://YOUR_PRIVATE_BUCKET/models/HNT_best.pt --sse AES256
```

The workflow syncs these objects onto the EC2 host over its instance role before starting the container. It expects:

- `.env` containing `APP_AUTH_USERNAME`, a unique `APP_AUTH_PASSWORD` (16+ characters), and any deployment-specific settings.
- `models/` containing `detection_best.pt`, `maskrcnn_sperm_latest.pth`, and `HNT_best.pt`.
- It creates `data/uploads/`, `data/outputs/`, and `data/ultralytics/` and assigns them to UID 10001 (the container user).

The `.env` file and all model weights must exist before deployment; the workflow reports each missing file separately. Keep `.env` private and ensure each model filename matches exactly.

The deployment workflow publishes port `5002` on the EC2 host so the app can be reached by public IP. In the EC2 security group, add an inbound TCP `5002` rule with **Source = My IP** (your current public IP as `/32`); do not allow `0.0.0.0/0`. Then open `http://<EC2-PUBLIC-IP>:5002` and sign in with the `.env` credentials.

This direct-IP option uses plain HTTP. Basic-auth credentials and uploaded videos are not encrypted in transit, so use it only for temporary testing on a trusted network. For production access, use a domain with HTTPS through a TLS reverse proxy or load balancer, and limit the EC2 security group to that proxy. The workflow mounts model files read-only, keeps data under `data/`, waits for the container health check, and restores the previous container if deployment fails.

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
