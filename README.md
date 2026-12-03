# ModelDoctor

**A local-first platform for diagnosing dataset quality issues and understanding potential causes of machine learning model failures.**

ModelDoctor is being developed to help ML practitioners inspect datasets, identify data-quality risks, and receive structured diagnostic findings before or during model development. Its design prioritizes local processing so uploaded datasets remain in the user's environment.

> **Project status:** Backend milestones M1–M5.6 completed. The current implementation includes project management, dataset upload and management, dataset loading and validation, and a rule-based dataset diagnostic engine.

---

## Current Features

### Project management
- Create and manage diagnostic projects.
- Store project metadata such as name and description.
- Track project creation and update timestamps.

### Dataset upload and management
- Upload datasets to a project.
- Manage dataset records and associated metadata.
- Validate uploaded files and handle upload-related errors.

### Dataset loading and validation
- Load uploaded datasets for inspection.
- Validate dataset structure and report supported validation issues.

### Dataset diagnostics
The current diagnostic engine identifies findings including:

- Missing values
- Duplicate records
- Constant columns
- Near-constant columns
- High-cardinality columns
- Potential identifier columns
- Outliers
- Target-related issues

Findings are represented with structured details and severity levels.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Backend API | Python, FastAPI |
| Data validation | Pydantic |
| Database access | SQLAlchemy |
| Database | PostgreSQL |
| Database migrations | Alembic |
| Data processing | pandas, NumPy |
| Testing | pytest |
| API documentation | OpenAPI / Swagger UI |

---

## Project Structure

```text
ModelDoctor/
├── backend/
│   ├── alembic/              # Database migration files
│   ├── app/
│   │   ├── api/              # Versioned API routes
│   │   ├── core/             # Application configuration and core utilities
│   │   ├── db/               # Database setup
│   │   ├── ml/
│   │   │   └── dataset/
│   │   │       └── diagnostics/  # Dataset diagnostic engine
│   │   ├── models/           # Database models
│   │   ├── repositories/     # Data-access layer
│   │   ├── schemas/           # Request and response schemas
│   │   └── services/          # Application services
│   ├── tests/
│   │   ├── api/
│   │   ├── fixtures/
│   │   └── unit/
│   ├── .env.example
│   ├── alembic.ini
│   └── requirements.txt
├── swagger_samples/          # Sample datasets for API testing
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or later (use the version compatible with the project's dependencies)
- PostgreSQL
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Uditya-Narayan-Srivastava/ModelDoctor.git
cd ModelDoctor
```

### 2. Create and activate a virtual environment

From the repository root:

```bash
python -m venv backend/.venv
```

**Windows PowerShell:**

```powershell
.\backend\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source backend/.venv/bin/activate
```

### 3. Install dependencies

```bash
cd backend
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file using the example:

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Review `.env` and set the database connection string and other settings for your local environment. Do not commit real passwords, tokens, or secrets.

### 5. Create the PostgreSQL database

Create a PostgreSQL database and user for your local installation. Update `DATABASE_URL` in `backend/.env` to match your database credentials.

### 6. Apply database migrations

From the `backend` directory:

```bash
alembic upgrade head
```

### 7. Start the API server

```bash
uvicorn app.main:app --reload
```

The API server's default local address is:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

If your application entry point or configured port differs, use the corresponding settings in the backend.

---

## Running Tests

From the `backend` directory, run:

```bash
python -m pytest
```

The latest recorded regression run for the completed M1–M5.6 implementation reported:

```text
396 passed, 3 warnings
```

The warnings were deprecation warnings; they did not cause the test suite to fail.

---

## Privacy and Data Handling

ModelDoctor is designed around local-first processing. Run the backend and database in your own environment and avoid uploading private datasets or credentials to public repositories.

- Keep your real `.env` file out of Git.
- Never commit private datasets, uploaded user files, database dumps, or secrets.
- Use synthetic sample data when sharing examples or reproducing issues.

---

## Development Roadmap

The project is under active development. Planned work may include:

- Expanding diagnostic coverage and improving diagnostic explanations.
- Connecting dataset-level findings with model evaluation and failure analysis.
- Adding guided remediation recommendations and controlled fix workflows.
- Improving reporting and the overall user experience.

Roadmap items are plans, not claims that those capabilities are already implemented.

---

## Contributing

This project is actively evolving. For a proposed change:

1. Create a focused branch.
2. Make the change and add or update tests.
3. Run the test suite.
4. Submit a pull request describing the change and its validation.

---

## License

No license has been specified yet. Until a license is added to this repository, all rights are reserved by the copyright holder.
