# Setup and reproduction guide

For the headline table only, use `make reproduce-headline` from the repository root
after installing the locked environment. It aggregates saved artifacts, without
model fitting or new holdout scoring. `make check-headline` detects drift.
Full study refits are separate, slower operations documented in [study details](studies.md).

### Prerequisites
- Python 3.11 or 3.12
- Git
- (Optional) Docker & Docker Compose

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system.git
cd cardiovascular-risk-ml-system

# Create and activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements-phase1.lock.txt
```

### 2. Train the Machine Learning Pipeline

To audit evaluation and assess stability without changing the release or scoring
the reused holdout, run the [evaluation review](evaluation_review.md):

```bash
python -m src.models.evaluation_review
python -m src.models.validate_evaluation_review
```

The checked-in application release can be served directly. To rebuild it, compare
all seven families with nested and held-out-site validation, then package the
combined winner with training-only SHAP data:

```bash
python -m src.models.train --dataset multicenter
python -m src.models.release
```

Stop the application before rebuilding release files. The historical Cleveland
procedure remains available with `python -m src.models.train --dataset cleveland`
and writes to `models/cleveland-retrained/` to protect the active release and original artifacts.
API clients must include `input_schema_version: "uci-heart-v1"`; see the
[input contract](api.md) for UCI category codes.

### 3. Run the Automated Test Suite

```bash
pytest -v --cov=src --cov=app tests/
```

### 4. Launch the Web Application

```bash
uvicorn app.main:app --reload --port 8000
```

Open your browser at:
- **Web Dashboard**: [http://localhost:8000](http://localhost:8000)
- **Interactive API Documentation (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative API Docs (ReDoc)**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## Running with Docker Compose

To run the local research demo with SQLite and an optional private-history volume:

```bash
docker compose up --build
```

Access the service at [http://localhost:8000](http://localhost:8000). Compose binds the host port to loopback and disables storage by default; see the [private-history guide](security_privacy.md).

---

