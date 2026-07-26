# Master's Thesis — Machine Learning model for identifying real estate opportunities in Amsterdam

## Project description

This repository contains the complete implementation of a system that detects undervalued properties in the Amsterdam real estate market. The project combines a *scraper* for [Funda.nl](https://www.funda.nl/), a Django REST *backend* with PostgreSQL, a *Machine Learning* *pipeline* that trains a price-prediction model, and a *frontend* built with React and TypeScript that visualizes the detected opportunities. A property is considered an **opportunity** when its price is at least 10% below the price predicted by the model.

## Author

**Carlos Ibáñez Sánchez**

Master's Degree in Data Science, Universitat Oberta de Catalunya (UOC)

Email: carlosibasam@uoc.edu

## Date

May 2026

## System architecture

The system is made up of four independent services orchestrated with Docker Compose:

1. **Scraper** (Python + Selenium + BeautifulSoup): Extracts properties from Funda.nl and sends them to the *backend* via a REST API.
2. **Backend** (Django + Django REST Framework): Validates the data, persists it in PostgreSQL, and exposes the API for the *frontend* and the ML *pipeline*.
3. **Database** (PostgreSQL): Stores the properties, ML models, predictions, and neighborhood statistics.
4. **ML Pipeline** (Python): Trains the model on historical properties and detects opportunities among the active ones.
5. **Frontend** (React + TypeScript): Consumes the API and visualizes the real estate opportunities in Amsterdam.

The following diagram shows the end-to-end technology solution: how data flows from Funda.nl through the scraper, backend, database, and ML pipeline, and finally to the user in the frontend. All services run as containers orchestrated by Docker Compose.

```mermaid
flowchart TB
    Funda["Funda.nl<br/>Property listings"]
    User["User<br/>Web browser"]

    subgraph Docker["🐳 Docker Compose"]
        direction TB
        Scraper["Scraper<br/>Python · Selenium · BeautifulSoup"]
        Backend["Backend API<br/>Django · Django REST Framework"]
        DB[("PostgreSQL<br/>properties · models<br/>predictions · neighborhood stats")]
        ML["ML Pipeline<br/>Python · scikit-learn<br/>training + opportunity detection"]
        Frontend["Frontend<br/>React · TypeScript · Vite"]
    end

    Funda -->|"1 · Scrape active listings"| Scraper
    Scraper -->|"2 · POST /api/properties/ (Upsert by URL)"| Backend
    Backend <-->|"3 · Read / Write (ORM)"| DB
    DB -->|"4 · Historical + Active properties"| ML
    ML -->|"5 · Trained model + Predictions"| Backend
    Frontend -->|"6 · REST API (opportunities, model metrics)"| Backend
    User -->|"7 · Explore opportunities on a map"| Frontend
```

## Project structure

```plaintext
Thesis Repo/
│
├── backend/                          # Django REST API
│   ├── config/                       # Settings, URLs, health checks
│   ├── properties/                   
│   │   ├── models.py                 # Property, MLModel, Prediction, NeighborhoodStats
│   │   ├── views.py                  # ViewSets + opportunities action
│   │   ├── serializers.py            # Serializers
│   │   ├── constants.py              # Validations and choices
│   │   ├── admin.py                  # Admin panel
│   │   ├── management/commands/      # Custom commands
│   │   │   ├── run_ml_pipeline.py
│   │   │   ├── load_neighborhood_stats.py
│   │   │   └── load_properties.py
│   │   └── tests/                    # Backend tests
│   ├── requirements.txt              # Backend-specific requirements for Docker
│   └── Dockerfile
│
├── scraper/                          # Funda.nl scraper
│   ├── clients/                      # HTTP and Selenium clients
│   ├── processors/                   # Listing parsers
│   ├── config/                       # Scraper configuration
│   ├── scraper.py                    # Entry point (manual mode)
│   ├── tests/                        # Scraper unit tests
│   ├── requirements.txt              # Scraper-specific requirements for Docker
│   └── Dockerfile
│
├── ml_pipeline/                      # Machine Learning pipeline
│   ├── data_preparation/
│   │   └── data_transformer.py       # Cleaning + feature engineering
│   ├── modeling/
│   │   ├── model_trainer.py          # Comparison + CV-5
│   │   ├── hyperparameter_tuner.py   # RandomizedSearchCV
│   │   ├── opportunity_detector.py   # Opportunity detection
│   │   └── hyperparameter_tuning.ipynb
│   ├── eda/
│   │   ├── eda_helper.py
│   │   └── eda.ipynb                 # Exploratory data analysis
│   ├── tests/                        # ML pipeline tests
│   ├── ml_config.py                  # Centralized configuration
│   └── main_pipeline.py              # Pipeline orchestrator
│
├── frontend/                         # React + TypeScript frontend
│   ├── src/
│   │   ├── components/               # PropertyMap, PropertyCard, Filters, ...
│   │   ├── services/api.ts           # Axios API client
│   │   ├── hooks/                    # useOpportunities, useProperties
│   │   ├── types/                    # TypeScript types
│   │   └── App.tsx
│   ├── package.json
│   ├── .env 
│   ├── .env.example
│   └── Dockerfile
│
├── data/                             # Datasets and results
│   ├── properties.csv                # Properties CSV
│   ├── property_images.csv           # Property images CSV
│   ├── amsterdam_neighborhood_stats.csv  # WOZ stats by neighborhood
│   └── ml_results/                   # Pipeline results (CSVs, .pkl, JSON)
│
├── docker-compose.yml                # Service orchestration
├── .env                              # Environment variables
├── .env.example                      # Environment variables template
├── .gitignore
├── requirements.txt                  # Centralized Python dependencies (36 packages)
├── LICENSE
└── README.md
```

## Prerequisites

Before starting, make sure you have installed:

- **Docker** ≥ 20.10 and **Docker Compose** ≥ 2.0

## Installation

### 1. Clone the repository

```bash
git clone <repo-url>
cd "Thesis_ML_RealEstate_Opportunities_Amsterdam"
```

### 2. Configure environment variables

Copy the template and fill in the values:

```bash
cp .env.example .env
```

Edit `.env` with your own values.


### 3. Deployment with Docker

Build and start all services:

```bash
docker compose up --build
```

On the first run it:

- Builds the *scraper*, *backend*, and *frontend* images.
- Starts PostgreSQL.
- Launches the *backend* and the *frontend*.

Once everything is up:

- *Frontend*: <http://localhost:3000>
- *Backend* API: <http://localhost:8000/api/>
- Django admin panel: <http://localhost:8000/admin/>
- *Health check*: <http://localhost:8000/health/>

## Initial setup

Once the services are up, there are three initial tasks that are run **only once**.

### 1. Apply the database migrations

Create the tables in PostgreSQL from the Django models:

```bash
docker exec tfm_backend python manage.py migrate
```

This command creates the `Property`, `MLModel`, `Prediction`, `NeighborhoodStats`, and `PropertyImage` tables in the database.

### 2. Create a Django superuser

Required to access the admin panel (`/admin/`):

```bash
docker exec -it tfm_backend python manage.py createsuperuser
```

It will ask for a username, email, and password.

### 3. Load the neighborhood statistics (WOZ)

These official statistics from the Amsterdam City Council (2025) feed three of the model's *features* (`neighborhood_avg_price`, `neighborhood_avg_area`, `neighborhood_property_count`). They are loaded only once:

```bash
docker exec -it tfm_backend python manage.py load_neighborhood_stats
```

It reads `data/amsterdam_neighborhood_stats.csv` and persists it in the `NeighborhoodStats` table.

### 4. (Optional) Load properties and images from CSV

If you want to start with the existing *dataset* (without having to wait for the *scraper*) and reproduce the project's results:

```bash
docker exec -it tfm_backend python manage.py load_properties
```

This command:
- Reads `data/properties.csv` and persists it in the `Property` table using *upsert* by URL.
- Reads `data/property_images.csv` and loads the images associated with each property into the `PropertyImage` table.

## Usage workflow

### 1. Extract data with the *scraper*

The *scraper* is run to scrape properties from Funda.nl:

```bash
docker exec -it tfm_scraper python scraper.py
```

The *scraper*:

1. Automatically marks existing properties as inactive.
2. Goes through Funda.nl page by page extracting active properties.
3. Sends each listing to the *backend* via `POST /api/properties/` with an *upsert* pattern by URL.
4. Properties that already exist are updated; new ones are created with `is_active=True`.


### 2. Run the Machine Learning *pipeline*

Once there are enough properties in the database (active and inactive), the model is trained and opportunities are detected:

```bash
docker exec -it tfm_backend python manage.py run_ml_pipeline --source postgresql
```

**Optional arguments:**

- `--source csv`: Loads properties from `data/properties.csv` (useful for reproducibility).
- `--no-save`: Does not export local CSVs (only updates PostgreSQL).

### 3. Visualize the results in the browser

Open <http://localhost:3000> to visualize:

- **Opportunities**: Undervalued properties with their predicted price, discount, and potential savings, shown on an interactive map and individually.
- **ML Model**: Metrics of the active model, a model comparison table, and feature importance.
- **All Properties**: Full catalog of active properties with filters.

### 4. (Optional) Run the *notebooks* for analysis

The EDA and *hyperparameter tuning* *notebooks* are in `ml_pipeline/`. Run them to obtain the results of the analyses developed.


## Python dependencies

The project uses a **single `requirements.txt` file** with the packages needed to run the project.

The project uses **three dependency files**, one for each service:

- **`requirements.txt`**: Full dependencies for local use.
- **`backend/requirements.txt`**: Dependencies for the backend in Docker.
- **`scraper/requirements.txt`**: Dependencies for the scraper in Docker.

### Installation

**With Docker**: The Dockerfiles automatically install the required dependencies when you run `docker compose up --build`.

**Without Docker** (to run locally):

```bash
pip install -r requirements.txt
```


## Tests

The project includes unit and integration tests:

```bash
# Backend tests
docker exec -it tfm_backend python manage.py test

# ML pipeline tests
docker exec -it tfm_backend pytest /ml_pipeline/tests/

# Scraper tests
docker exec -it tfm_scraper pytest /app/tests/
```


## Useful commands

```bash
# View the logs of a service
docker logs -f tfm_backend
docker logs -f tfm_scraper

# Access the Django shell
docker exec -it tfm_backend python manage.py shell

# Access PostgreSQL
docker exec -it tfm_database psql -U tfm_user -d amsterdam_properties

# Restart a service
docker restart tfm_backend

# Stop everything
docker compose down

# Stop and also remove the database volume (DELETES the data)
docker compose down -v

# Rebuild containers after code changes
docker compose up --build -d

# View service status
docker compose ps

# View the logs of all services
docker compose logs -f
```

## License

All rights reserved.
