# Deploying to AWS EC2

This guide deploys the API + dashboard stack to a single EC2 instance using
Docker Compose — the simplest production-like deployment path, appropriate
for a portfolio demo or a small internal tool. For a real bank workload,
see "Scaling beyond a single instance" at the bottom.

## 1. Launch the instance

1. EC2 → Launch Instance
   - AMI: **Ubuntu Server 22.04 LTS** (or later)
   - Instance type: **t3.medium** (2 vCPU / 4 GB) is enough for this stack;
     use t3.large if you'll also retrain models on the box.
   - Storage: 20 GB gp3 is comfortable (model artifacts + Docker images).
2. **Security group** — open only what you need:
   | Type | Port | Source | Purpose |
   |---|---|---|---|
   | SSH | 22 | your IP only | admin access |
   | Custom TCP | 8000 | your IP, or a load balancer | API |
   | Custom TCP | 8501 | your IP, or a load balancer | Dashboard |

   Do not open 8000/8501 to `0.0.0.0/0` for anything beyond a demo — put a
   reverse proxy (step 5) or an ALB with auth in front for anything real.
3. Create/select a key pair and launch.

## 2. Install Docker on the instance

```bash
ssh -i your-key.pem ubuntu@<EC2_PUBLIC_IP>

sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker $USER
# log out and back in for the group change to take effect
```

## 3. Get the code onto the instance

```bash
git clone https://github.com/<your-username>/credit-risk-platform.git
cd credit-risk-platform
```

## 4. Generate the model artifacts and start the stack

The repo's `.gitignore` excludes the trained model files and raw dataset by
design (see README "Note on repo size"), so run the pipeline once on the
instance before starting the containers:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_pipeline.sh          # ~1-2 minutes on a t3.medium
deactivate

docker compose up --build -d
docker compose ps                      # both services should show "healthy"
```

Visit `http://<EC2_PUBLIC_IP>:8000/docs` and `http://<EC2_PUBLIC_IP>:8501`.

## 5. (Recommended) Put Nginx in front with HTTPS

```bash
sudo apt-get install -y nginx certbot python3-certbot-nginx
```

Minimal reverse-proxy config (`/etc/nginx/sites-available/credit-risk`):

```nginx
server {
    listen 80;
    server_name your-domain.example.com;

    location /api/ {
        proxy_pass http://localhost:8000/;
        proxy_set_header Host $host;
    }

    location / {
        proxy_pass http://localhost:8501/;
        proxy_set_header Host $host;
        proxy_set_header Upgrade $http_upgrade;   # Streamlit needs websockets
        proxy_set_header Connection "upgrade";
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/credit-risk /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d your-domain.example.com   # free TLS cert
```

Then close ports 8000/8501 in the security group entirely and only expose
80/443 through Nginx.

## 6. Keep it running across reboots

```bash
# docker-compose.yml already sets `restart: unless-stopped` on both
# services, so a reboot brings the containers back automatically once
# the Docker daemon starts. Confirm the daemon itself is enabled:
sudo systemctl enable docker
```

## 7. Updating after a code change

```bash
git pull
bash scripts/run_pipeline.sh    # only needed if src/ or the data changed
docker compose up --build -d
```

## Scaling beyond a single instance

This single-EC2 setup is intentionally simple for a demo/portfolio
deployment. A production credit-risk service at bank scale would typically
add:

- **ECS/EKS** instead of a lone Docker Compose host, for rolling deploys and
  auto-scaling the API independently of the dashboard.
- **A model registry** (e.g. MLflow or SageMaker Model Registry) instead of
  pickled files in the image, so a new model version can be promoted without
  rebuilding the container.
- **An artifact/feature store** so training and serving read features from
  the same governed source (avoiding train/serve skew).
- **Batch re-scoring via Step Functions/Airflow** for the overnight
  portfolio-wide PSI/drift check described in the README's "Monitoring"
  section, alerting if the live population drifts from the training
  population.
- **A managed queue (SQS) in front of `/predict`** if request volume could
  spike beyond what synchronous EC2 instances comfortably absorb.
