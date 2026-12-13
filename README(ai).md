# San3a (صنعة) — AI Pricing & Technician Recommendation Engine
## Backend & Database Integration Guide

> **Document Purpose:** This document is the primary technical integration reference for the **Backend** and **Database** engineering teams. It is derived directly from inspecting the existing AI/ML codebase (`app.py`, `pricing.py`, `recommender.py`, `srs_clean_with_modeling_rating_v4.ipynb`, and `models/`).
>
> **Important Architectural Note:** In the current repository, the "AI Agent" is **not** a conversational LLM/chatbot agent. It is a **tabular Machine Learning & content-based recommendation engine** (built with Python, `scikit-learn`, `pandas`, `numpy`, and `joblib`) currently exposed only through a standalone **Streamlit prototype (`app.py`)** reading from local CSV and `.joblib` files. There are **no existing REST APIs, database connections, authentication layers, or environment variables** in the codebase yet. Everything beyond the core ML/pricing/ranking logic is explicitly marked below as **To Be Implemented** or **Needs Confirmation**.

---

## Table of Contents

1. [Existing Codebase Analysis](#1-existing-codebase-analysis)
2. [Backend Requirements](#2-backend-requirements)
3. [Database Requirements](#3-database-requirements)
4. [AI Engine Integration Requirements](#4-ai-engine-integration-requirements)
5. [End-to-End Data Flow](#5-end-to-end-data-flow)
6. [Environment Variables & Configuration](#6-environment-variables--configuration)
7. [Team Responsibility Breakdown](#7-team-responsibility-breakdown)
8. [Integration & Testing Checklist](#8-integration--testing-checklist)
9. [Technical Recommendations & Gaps](#9-technical-recommendations--gaps)

---

## 1. Existing Codebase Analysis

### 1.1 Project File Structure

```text
srs dataset/
├── app.py                                   # Standalone Streamlit UI (RTL Arabic prototype)
├── pricing.py                               # Shared duration-to-price & quote calculation logic
├── recommender.py                           # Shared content-based technician ranking logic
├── srs_clean_with_modeling_rating_v4.ipynb  # Offline EDA, cleaning, training & artifact export notebook
├── requirements.txt                         # Runtime dependencies (streamlit, pandas, numpy, scikit-learn, joblib)
├── README.md                                # Integration documentation (this file)
├── models/
│   ├── duration_model.joblib                # Active: per-service job duration model + metadata (4 KB)
│   ├── tech_table.csv                       # Active: 20,000 aggregated technician-service profiles (3.4 MB)
│   ├── rating_model.joblib                  # Unused in app: HistGBRegressor for final_rating (480 KB)
│   ├── rating_model_v2.joblib               # Unused in app: HistGBClassifier for 5-star rating (2.5 MB)
│   └── rating_model_3class.joblib           # Unused in app: HistGBClassifier for 3-class sentiment (1.0 MB)
├── service_feedback_dataset_Last.csv        # Raw historical job & feedback dataset (300,000 rows, 39.5 MB)
├── egypt_areas_300k.csv                     # Reference Egyptian governorate/city/area lookup (300,000 rows, 43.6 MB)
└── egyptian_male_names_300k.csv            # Synthetic technician name source used in notebook (16.7 MB)
```

### 1.2 How the Existing System Works

1. **Offline Training (`srs_clean_with_modeling_rating_v4.ipynb`):**
   - Loads `service_feedback_dataset_Last.csv` (300,000 historical service records across 15 service types).
   - Cleans numeric outliers, standardizes text (`service_type`, `day_of_week`, `time_of_day`, `weather_condition`), and performs technician-grouped train/test splitting (`GroupShuffleSplit` on `technician_id`, 80/20).
   - **Section 7 (Rating Models — currently unused in `app.py`):** Trains 3 models predicting `final_rating` from **11 post-job sub-ratings** (`punctuality_rating`, `professionalism_rating`, etc.) plus `service_type` (and `day_of_week`/`time_of_day`/`weather_condition` in v1, or `n_missing`/`mean_sub` in v2/3class).
   - **Section 8 (Duration Model — active in `app.py`):** Trains `duration_model.joblib` (`Pipeline` with `OneHotEncoder` + `LinearRegression`, model name `"per-service mean"`). Request-time context columns (`day_of_week`, `time_of_day`, `weather_condition`) showed `< 0.5%` effect on duration, so the deployed model uses `service_type` only (`MAE = 24.97 min`, `RMSE = 36.87 min`, `R2 = 0.565` on `n_test = 59,110`). Also stores `duration_range_by_service` (10th–90th percentile minutes).
   - **Section 9 (Technician Profile Table — active in `app.py`):** Aggregates `service_feedback_dataset_Last.csv` by `(technician_id, service_type)` into `models/tech_table.csv` (20,000 rows, 20,000 unique technicians, 15 services, 27 governorates, 196 cities, 1,389 areas). Computes Bayesian-smoothed rating (`PRIOR_JOBS = 10`) and technician `avg_price`.
   - **Important Synthetic Data Caveat:** Because `service_feedback_dataset_Last.csv` lacks technician names and locations, the notebook randomly samples `technician_name` from `egyptian_male_names_300k.csv` and `governorate`/`city`/`area` from `egypt_areas_300k.csv` (`random_state=42`). **In production, these must be replaced by real technician records from the Database.**

2. **Pricing Engine (`pricing.py`):**
   - Contains hardcoded `HOURLY_RATES` (EGP/hour) for 15 services, `PROVISIONAL_RATES = {"it_support"}` (`120.00` EGP/hr, pending team confirmation), and `COMMISSION_RATE = 0.15` (15%).
   - `quote(artifact, service_type)` predicts `duration_minutes` (and 10th–90th percentile range) from `duration_model.joblib` and computes:
     - `working_hours = duration_minutes / 60`
     - `labor_cost_egp = hourly_rate_egp * working_hours`
     - `app_commission_egp = labor_cost_egp * 0.15`
     - `customer_total_egp = labor_cost_egp + app_commission_egp`
     - Also returns `total_low_egp` and `total_high_egp` using the 10th/90th duration percentiles.

3. **Technician Recommender (`recommender.py`):**
   - `recommend(tech, service_type, governorate=None, city=None, area=None, predicted_price=None, top_k=5, min_jobs=5)`:
     - Filters `tech` by `service_type` and prefers the selected `governorate` (if any technicians exist there).
     - Assigns location match tier `loc_tier`: `3` = exact `area` (within `city` & `governorate`), `2` = same `city` (within `governorate`), `1` = same `governorate`, `0` = other.
     - Relaxes `min_jobs` across `(min_jobs, 3, 2, 1)` on the tightest selected location scope so sparse areas still return candidates, keeping higher-tier candidates even if their job count is lower.
     - Ranks candidates using weighted normalized sub-scores:
       ```text
       score = 0.40 * s_rating + 0.25 * s_location + 0.20 * s_price + 0.15 * s_speed
       ```
       where:
       - `s_rating = (bayes_rating - 1) / 4`
       - `s_location = {3: 1.0, 2: 0.7, 1: 0.3, 0: 0.0}` (or `0.5` if `governorate` is omitted)
       - `s_price = 1 - min(|avg_price - predicted_price| / predicted_price, 1)` (or `0.5` if `predicted_price` is omitted/0)
       - `s_speed = 1 - (avg_response - min_resp) / (max_resp - min_resp + 1e-9)`
     - Sorts strictly by `["loc_tier", "score"]` descending and returns top `top_k` rows rounded to 2 decimal places.

4. **Current Prototype UI (`app.py`):**
   - Loads `models/duration_model.joblib`, `models/tech_table.csv`, and `egypt_areas_300k.csv` into memory via `@st.cache_resource`.
   - Provides Arabic UI labels (`SERVICE_LABELS`), cascading `governorate -> city -> area` selectors, `top_k` slider (`1` to `10`, default `5`), price breakdown cards, and ranked technician table.

### 1.3 Existing Integrations & Dependencies

| Component | Current Status | Notes |
|---|---|---|
| External HTTP APIs / Webhooks | **None** | Pure local Python execution |
| LLM / Chat APIs | **None** | Tabular ML only (`scikit-learn`) |
| Database Connections | **None** | Reads local `.csv` and `.joblib` files |
| Authentication / RBAC | **None** | Open Streamlit page |
| Real-time / WebSockets | **None** | Synchronous request/response inside Streamlit |
| File Upload / Download | **None** | Static local artifacts only |

---

## 2. Backend Requirements

> **Status:** **All Backend APIs are To Be Implemented.** The Backend team must expose public APIs for the Frontend/Mobile apps and communicate with the Python AI Engine (either by hosting the Python AI Engine as an internal HTTP microservice e.g. FastAPI, or embedding `pricing.py` + `recommender.py` directly inside a Python Backend).

### 2.1 Architecture Options (Needs Confirmation)

- **Option A (Recommended — Decoupled Microservice):** Backend (Node.js / Java / .NET / Python) handles Auth, CRUD, Booking, and DB access, and calls a dedicated Python AI FastAPI service (`/internal/ai/*`) that keeps `duration_model.joblib` and the active technician cache in memory.
- **Option B (Monolithic Python Backend):** FastAPI/Django Backend directly imports `pricing.py` and `recommender.py` and queries PostgreSQL directly.

### 2.2 Public API Endpoints (Frontend ↔ Backend) — *To Be Implemented*

All endpoints below require JSON (`Content-Type: application/json`) unless noted.

#### A. Catalog & Location Reference Endpoints

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/v1/services` | `GET` | Public / Customer | List supported services, localized labels, hourly rates, and provisional status |
| `/api/v1/locations/governorates` | `GET` | Public / Customer | List available governorates (replaces reading `egypt_areas_300k.csv`) |
| `/api/v1/locations/cities?governorate=...` | `GET` | Public / Customer | List cities within a governorate |
| `/api/v1/locations/areas?governorate=...&city=...` | `GET` | Public / Customer | List areas/districts within a city |

**Example — `GET /api/v1/services` Response (`200 OK`):**
```json
{
  "commission_rate": 0.15,
  "services": [
    {
      "service_type": "plumbing",
      "label_ar": "سباكة",
      "label_en": "Plumbing",
      "hourly_rate_egp": 160.0,
      "rate_is_provisional": false,
      "is_active": true
    },
    {
      "service_type": "it_support",
      "label_ar": "كمبيوتر ودعم فني",
      "label_en": "IT Support",
      "hourly_rate_egp": 120.0,
      "rate_is_provisional": true,
      "is_active": true
    }
  ]
}
```

**Example — `GET /api/v1/locations/areas?governorate=القاهرة&city=مصر الجديدة` Response (`200 OK`):**
```json
{
  "governorate": "القاهرة",
  "city": "مصر الجديدة",
  "areas": [
    { "area_id": 4942, "area": "الميريلاند", "area_type": "urban" },
    { "area_id": 4943, "area": "الكوربة", "area_type": "urban" }
  ]
}
```

#### B. Price Quote & Technician Recommendation Endpoints

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/v1/quotes` | `POST` | Customer (or Guest — *Needs Confirmation*) | Predict job duration and calculate labor, commission, and total price |
| `/api/v1/recommendations` | `POST` | Customer (or Guest — *Needs Confirmation*) | Generate quote + return top-K ranked technicians for service & location |

**Example — `POST /api/v1/quotes` Request:**
```json
{
  "service_type": "plumbing"
}
```
*Parameters:* `service_type` (string, required — must be one of the 15 known service keys).

**Example — `POST /api/v1/quotes` Response (`200 OK`):**
```json
{
  "quote_id": "qt_8f1c2b9a",
  "service_type": "plumbing",
  "duration_minutes": 76.2,
  "working_hours": 1.27,
  "hourly_rate_egp": 160.0,
  "labor_cost_egp": 203.26,
  "commission_rate": 0.15,
  "app_commission_egp": 30.49,
  "customer_total_egp": 233.75,
  "range_low_minutes": 50.5,
  "range_high_minutes": 102.3,
  "total_low_egp": 154.74,
  "total_high_egp": 313.82,
  "rate_is_provisional": false,
  "currency": "EGP",
  "materials_included": false
}
```

**Example — `POST /api/v1/recommendations` Request:**
```json
{
  "service_type": "plumbing",
  "governorate": "القليوبية",
  "city": "شبين القناطر",
  "area": "الزهويين",
  "top_k": 5,
  "min_jobs": 5
}
```
*Parameters & Validation:*
- `service_type` (string, required)
- `governorate` (string | null, optional)
- `city` (string | null, optional; if provided, `governorate` is required)
- `area` (string | null, optional; if provided, `governorate` and `city` are required)
- `top_k` (integer, optional, default `5`, range `1..10` in current UI, max configurable)
- `min_jobs` (integer, optional, default `5`, minimum `1`)

**Example — `POST /api/v1/recommendations` Response (`200 OK`):**
```json
{
  "recommendation_id": "rec_42d9a10e",
  "quote": {
    "quote_id": "qt_8f1c2b9a",
    "service_type": "plumbing",
    "duration_minutes": 76.2,
    "hourly_rate_egp": 160.0,
    "labor_cost_egp": 203.26,
    "app_commission_egp": 30.49,
    "customer_total_egp": 233.75,
    "range_low_minutes": 50.5,
    "range_high_minutes": 102.3,
    "total_low_egp": 154.74,
    "total_high_egp": 313.82,
    "rate_is_provisional": false
  },
  "location_fallback": {
    "requested_tier": "area",
    "exact_area_matches": 3,
    "exact_city_matches": 5,
    "notice": "Found 3 technicians in الزهويين first; filled remaining from شبين القناطر."
  },
  "technicians": [
    {
      "technician_id": 18,
      "technician_name": "Abdelrahman Elshazly",
      "governorate": "القليوبية",
      "city": "شبين القناطر",
      "area": "الزهويين",
      "n_jobs": 18,
      "avg_rating": 4.39,
      "avg_price": 241.8,
      "avg_response": 20.93,
      "score": 0.87
    },
    {
      "technician_id": 1,
      "technician_name": "Mazen Lashin",
      "governorate": "القليوبية",
      "city": "شبين القناطر",
      "area": "الزهويين",
      "n_jobs": 12,
      "avg_rating": 3.75,
      "avg_price": 249.85,
      "avg_response": 15.91,
      "score": 0.86
    }
  ]
}
```

#### C. Job Lifecycle, Feedback & Technician Management Endpoints — *To Be Implemented*

These endpoints do not exist in the prototype yet, but are **required** so the system moves beyond static CSVs and collects real operational & retraining data (see Notebook Section 11):

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/v1/jobs` | `POST` | Customer | Create a service booking with quoted price & selected technician |
| `/api/v1/jobs/{job_id}` | `GET` | Customer / Assigned Tech / Admin | Retrieve job details, quote snapshot, and status |
| `/api/v1/jobs/{job_id}/status` | `PUT` | Technician / Customer / Admin | Update job status (`accepted`, `arrived`, `in_progress`, `completed`, `cancelled`) and record `response_time_minutes` & `actual_duration_minutes` |
| `/api/v1/jobs/{job_id}/feedback` | `POST` | Customer | Submit `final_rating` (1–5) and the 11 sub-ratings after job completion |
| `/api/v1/technicians` | `POST` | Admin / Tech Onboarding | Create real technician profile + service capabilities + location |
| `/api/v1/technicians/{technician_id}` | `PUT` | Technician / Admin | Update technician location, active status, or offered services |
| `/api/v1/technicians/{technician_id}` | `DELETE` | Admin | Soft-delete/deactivate technician |

**Example — `POST /api/v1/jobs` Request & Response (`201 Created`):**
```json
// Request
{
  "recommendation_id": "rec_42d9a10e",
  "technician_id": 1,
  "service_type": "plumbing",
  "area_id": 1204,
  "day_of_week": "thursday",
  "time_of_day": "morning",
  "weather_condition": "sunny",
  "job_details": {
    "problem_type": "pipe_leak",
    "units_count": 1,
    "difficulty": "medium"
  }
}

// Response (201 Created)
{
  "job_id": "job_90012",
  "status": "pending",
  "service_type": "plumbing",
  "technician_id": 1,
  "quoted_total_egp": 233.75,
  "created_at": "2026-12-11T15:30:00Z"
}
```
> *Note on `job_details`:* Currently unused by `duration_model.joblib`, but explicitly requested in Notebook Section 11 so future retraining can predict job-specific durations instead of service-wide averages.

**Example — `POST /api/v1/jobs/{job_id}/feedback` Request & Response (`201 Created`):**
```json
// Request
{
  "punctuality_rating": 5.0,
  "professionalism_rating": 4.0,
  "communication_rating": 5.0,
  "handling_quality": 4.0,
  "cost_satisfaction": 4.0,
  "customer_satisfaction": 5.0,
  "customer_behavior": 5.0,
  "clarity_of_issue": 4.0,
  "safety_and_environment": 5.0,
  "customer_punctuality": 5.0,
  "worker_satisfaction": 4.0,
  "final_rating": 5.0
}

// Response (201 Created)
{
  "feedback_id": "fb_7731",
  "job_id": "job_90012",
  "final_rating": 5.0,
  "technician_stats_updated": true
}
```

### 2.3 Internal Backend ↔ AI Engine Endpoints (If Option A Microservice Is Used) — *To Be Implemented*

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/internal/ai/quote` | `POST` | Internal API Key / mTLS | Calls `pricing.quote(artifact, service_type)` |
| `/internal/ai/recommend` | `POST` | Internal API Key / mTLS | Calls `pricing.quote` + `recommender.recommend` against latest technician stats |
| `/internal/ai/predict-rating` | `POST` | Internal API Key / mTLS | *(Optional — Needs Confirmation)* Calls `rating_model_v2` / `rating_model_3class` for feedback anomaly/sentiment checks |
| `/internal/ai/health` | `GET` | Internal | Verifies `duration_model.joblib` and technician snapshot are loaded |

**Example — `POST /internal/ai/recommend` Request (Backend → AI Engine):**
```json
{
  "service_type": "plumbing",
  "governorate": "القليوبية",
  "city": "شبين القناطر",
  "area": "الزهويين",
  "top_k": 5,
  "min_jobs": 5,
  "technicians": [
    {
      "technician_id": 1,
      "technician_name": "Mazen Lashin",
      "service_type": "plumbing",
      "governorate": "القليوبية",
      "city": "شبين القناطر",
      "area": "الزهويين",
      "n_jobs": 12,
      "avg_rating": 3.75,
      "bayes_rating": 3.73,
      "avg_response": 15.91,
      "avg_duration": 81.47,
      "avg_price": 249.85
    }
  ]
}
```
> *Design Note:* Passing `technicians` (or having the AI service query/cache `technician_services` directly from the DB) prevents the AI Engine from relying on the stale static `models/tech_table.csv` file.

### 2.4 Authentication, Authorization & Roles — *To Be Implemented*

None exist in the current codebase. Required for production:
- **Authentication:** JWT Bearer tokens (access + refresh) for public APIs; internal service token (`X-Internal-API-Key` or mTLS) for Backend ↔ AI Engine communication.
- **Roles:**
  - `customer`: Can query services/locations, request quotes/recommendations, create jobs, view own jobs, submit feedback for own completed jobs.
  - `technician`: Can view assigned jobs, update job execution timestamps/status, update own profile/availability/service areas.
  - `admin`: Can manage services, approve/modify `HOURLY_RATES` (including provisional `it_support` rate) and `COMMISSION_RATE`, manage technicians, view analytics/recommendation logs, and trigger model reloads/retraining.

### 2.5 Validation & Standard Error Handling — *To Be Implemented*

The existing Python modules raise `ValueError` for invalid inputs (`pricing.py`: unknown `service_type`, non-finite or `<= 0` working hours/duration). The Backend must map these to structured HTTP errors:

| HTTP Status | Error Code | Trigger Condition |
|---|---|---|
| `400 Bad Request` | `INVALID_LOCATION_HIERARCHY` | `area` passed without `city`/`governorate`, or `city` passed without `governorate` |
| `401 Unauthorized` | `AUTH_REQUIRED` | Missing or invalid JWT / internal API key |
| `403 Forbidden` | `FORBIDDEN_ROLE` | User role lacks permission for endpoint or resource |
| `404 Not Found` | `RESOURCE_NOT_FOUND` | `job_id` or `technician_id` does not exist |
| `422 Unprocessable Entity` | `VALIDATION_ERROR` | Unknown `service_type`, `top_k` outside `1..10`, ratings outside `1.0..5.0` |
| `503 Service Unavailable` | `AI_ENGINE_UNAVAILABLE` | AI microservice unreachable or `duration_model.joblib` failed to load |

**Standard Error JSON Format:**
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Unknown service_type: 'roofing'.",
    "details": {
      "field": "service_type",
      "allowed_values": ["ac_repair", "appliance_repair", "carpentry", "cleaning", "delivery", "electrical", "furniture_assembly", "furniture_moving", "it_support", "locksmith", "painting", "pest_control", "plumbing", "roof_leak_repair", "satellite_installation"]
    }
  }
}
```

### 2.6 Real-Time & File Upload/Download Requirements

- **Real-Time Communication:** **Not required for the AI Engine.** Both `pricing.quote()` and `recommender.recommend()` are deterministic, sub-second in-memory computations. *(Optional — Needs Confirmation: WebSockets/SSE/Push notifications may be added by Backend for job dispatch alerts, unrelated to the AI code.)*
- **File Upload / Download:** **Not required by the current codebase.** *(Optional — To Be Implemented only if Admin UI supports uploading new training CSVs or exporting `tech_table.csv` / `.joblib` artifacts, or if Customers upload problem photos for future vision/job-sizing models.)*

---

## 3. Database Requirements

> **Status:** **All Database schemas and connections are To Be Implemented.** Currently, all data resides in `models/tech_table.csv`, `egypt_areas_300k.csv`, `service_feedback_dataset_Last.csv`, and `models/duration_model.joblib`.

### 3.1 Required Tables & Columns

#### 1. `services`
Replaces hardcoded `pricing.HOURLY_RATES`, `pricing.PROVISIONAL_RATES`, `pricing.COMMISSION_RATE`, and `app.SERVICE_LABELS`.
- `service_type` `VARCHAR(64)` **PK** (e.g., `'plumbing'`, `'ac_repair'`)
- `label_en` `VARCHAR(100)` `NOT NULL`
- `label_ar` `VARCHAR(100)` `NOT NULL`
- `hourly_rate_egp` `NUMERIC(10,2)` `NOT NULL CHECK (hourly_rate_egp > 0)`
- `commission_rate` `NUMERIC(5,4)` `NOT NULL DEFAULT 0.1500 CHECK (commission_rate >= 0 AND commission_rate < 1)`
- `rate_is_provisional` `BOOLEAN` `NOT NULL DEFAULT FALSE`
- `predicted_duration_min` `NUMERIC(8,2)` `NULL` (cached from active duration model)
- `range_low_min` `NUMERIC(8,2)` `NULL` (10th percentile)
- `range_high_min` `NUMERIC(8,2)` `NULL` (90th percentile)
- `is_active` `BOOLEAN` `NOT NULL DEFAULT TRUE`
- `updated_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

#### 2. `areas`
Replaces `egypt_areas_300k.csv` (deduplicated canonical Egyptian locations).
- `area_id` `BIGINT` **PK**
- `governorate` `VARCHAR(100)` `NOT NULL`
- `governorate_en` `VARCHAR(100)` `NULL`
- `region` `VARCHAR(100)` `NULL`
- `city` `VARCHAR(100)` `NOT NULL`
- `area` `VARCHAR(150)` `NOT NULL`
- `area_type` `VARCHAR(50)` `NULL` (e.g., `'urban'`)
- `area_name` `VARCHAR(255)` `NULL`

#### 3. `users`
Required for Customer/Technician/Admin accounts (referenced by `customer_id` in dataset and auth).
- `user_id` `BIGSERIAL` **PK**
- `role` `VARCHAR(20)` `NOT NULL CHECK (role IN ('customer', 'technician', 'admin'))`
- `full_name` `VARCHAR(150)` `NOT NULL`
- `email` `VARCHAR(255)` `UNIQUE NOT NULL`
- `phone` `VARCHAR(30)` `UNIQUE NULL`
- `password_hash` `TEXT` `NOT NULL`
- `is_active` `BOOLEAN` `NOT NULL DEFAULT TRUE`
- `created_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

#### 4. `technicians`
Replaces synthetic names and locations generated in notebook Section 9.
- `technician_id` `BIGINT` **PK** (supports existing IDs `1..20000` during migration)
- `user_id` `BIGINT` **FK → `users.user_id`** (`UNIQUE`, nullable during initial CSV seed migration)
- `technician_name` `VARCHAR(150)` `NOT NULL`
- `area_id` `BIGINT` **FK → `areas.area_id`** `NULL`
- `governorate` `VARCHAR(100)` `NOT NULL` (denormalized or joined from `areas` for fast filtering)
- `city` `VARCHAR(100)` `NOT NULL`
- `area` `VARCHAR(150)` `NOT NULL`
- `is_available` `BOOLEAN` `NOT NULL DEFAULT TRUE`
- `created_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

#### 5. `technician_services`
Replaces `models/tech_table.csv` (many-to-many `(technician_id, service_type)` capability + live aggregated metrics).
- `technician_id` `BIGINT` **FK → `technicians.technician_id`**
- `service_type` `VARCHAR(64)` **FK → `services.service_type`**
- **Composite PK:** `(technician_id, service_type)`
- `n_jobs` `INTEGER` `NOT NULL DEFAULT 0 CHECK (n_jobs >= 0)`
- `avg_rating` `NUMERIC(4,3)` `NULL CHECK (avg_rating BETWEEN 1.0 AND 5.0)`
- `bayes_rating` `NUMERIC(5,4)` `NULL CHECK (bayes_rating BETWEEN 1.0 AND 5.0)` (computed with `PRIOR_JOBS = 10` per Section 9)
- `avg_response` `NUMERIC(8,2)` `NULL CHECK (avg_response >= 0)` (minutes)
- `avg_duration` `NUMERIC(8,2)` `NULL CHECK (avg_duration > 0)` (minutes, per-service outlier-capped)
- `avg_price` `NUMERIC(10,2)` `NULL CHECK (avg_price >= 0)` (`avg_duration / 60 * hourly_rate * (1 + commission_rate)`)
- `updated_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

#### 6. `jobs` (Service Requests & Executions)
Captures live requests, quote snapshots, actual execution times, and future job-detail features (Notebook Section 11).
- `job_id` `BIGSERIAL` **PK**
- `customer_id` `BIGINT` **FK → `users.user_id`** `NOT NULL`
- `technician_id` `BIGINT` **FK → `technicians.technician_id`** `NOT NULL`
- `service_type` `VARCHAR(64)` **FK → `services.service_type`** `NOT NULL`
- `area_id` `BIGINT` **FK → `areas.area_id`** `NULL`
- `recommendation_id` `BIGINT` **FK → `recommendation_logs.recommendation_id`** `NULL`
- `day_of_week` `VARCHAR(16)` `NOT NULL` (lowercase: `'monday'..'sunday'`)
- `time_of_day` `VARCHAR(16)` `NOT NULL` (`'morning' | 'afternoon' | 'evening' | 'night'`)
- `weather_condition` `VARCHAR(20)` `NULL` (`'sunny' | 'cloudy' | 'hot' | 'rainy' | 'stormy'`)
- `job_details_json` `JSONB` `NULL` *(for future duration model features: problem type, room count, m2, difficulty)*
- `predicted_duration_min` `NUMERIC(8,2)` `NOT NULL`
- `quoted_hourly_rate_egp` `NUMERIC(10,2)` `NOT NULL`
- `quoted_labor_egp` `NUMERIC(10,2)` `NOT NULL`
- `quoted_commission_egp` `NUMERIC(10,2)` `NOT NULL`
- `quoted_total_egp` `NUMERIC(10,2)` `NOT NULL`
- `actual_duration_minutes` `NUMERIC(8,2)` `NULL CHECK (actual_duration_minutes >= 0)`
- `response_time_minutes` `NUMERIC(8,2)` `NULL CHECK (response_time_minutes >= 0)`
- `status` `VARCHAR(24)` `NOT NULL DEFAULT 'pending'`
- `created_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`
- `completed_at` `TIMESTAMPTZ` `NULL`

#### 7. `job_feedback`
Matches the exact schema of `service_feedback_dataset_Last.csv` (plus optional ML predictions from `rating_model_v2` / `rating_model_3class`).
- `feedback_id` `BIGSERIAL` **PK**
- `job_id` `BIGINT` **FK → `jobs.job_id`** (`UNIQUE`, `NOT NULL`)
- `technician_id` `BIGINT` **FK → `technicians.technician_id`** `NOT NULL`
- `customer_id` `BIGINT` **FK → `users.user_id`** `NOT NULL`
- `punctuality_rating` `NUMERIC(3,2)` `NULL CHECK (punctuality_rating BETWEEN 1.0 AND 5.0)`
- `professionalism_rating` `NUMERIC(3,2)` `NULL CHECK (professionalism_rating BETWEEN 1.0 AND 5.0)`
- `communication_rating` `NUMERIC(3,2)` `NULL CHECK (communication_rating BETWEEN 1.0 AND 5.0)`
- `handling_quality` `NUMERIC(3,2)` `NULL CHECK (handling_quality BETWEEN 1.0 AND 5.0)`
- `cost_satisfaction` `NUMERIC(3,2)` `NULL CHECK (cost_satisfaction BETWEEN 1.0 AND 5.0)`
- `customer_satisfaction` `NUMERIC(3,2)` `NULL CHECK (customer_satisfaction BETWEEN 1.0 AND 5.0)`
- `customer_behavior` `NUMERIC(3,2)` `NULL CHECK (customer_behavior BETWEEN 1.0 AND 5.0)`
- `clarity_of_issue` `NUMERIC(3,2)` `NULL CHECK (clarity_of_issue BETWEEN 1.0 AND 5.0)`
- `safety_and_environment` `NUMERIC(3,2)` `NULL CHECK (safety_and_environment BETWEEN 1.0 AND 5.0)`
- `customer_punctuality` `NUMERIC(3,2)` `NULL CHECK (customer_punctuality BETWEEN 1.0 AND 5.0)`
- `worker_satisfaction` `NUMERIC(3,2)` `NULL CHECK (worker_satisfaction BETWEEN 1.0 AND 5.0)`
- `final_rating` `NUMERIC(3,2)` `NOT NULL CHECK (final_rating BETWEEN 1.0 AND 5.0)`
- `predicted_sentiment_3class` `VARCHAR(20)` `NULL` *(optional output from `rating_model_3class.joblib`)*
- `created_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

#### 8. `recommendation_logs`
Stores every recommendation event and ranked output for auditing, conversion tracking, and recommender tuning.
- `recommendation_id` `BIGSERIAL` **PK**
- `customer_id` `BIGINT` **FK → `users.user_id`** `NULL`
- `service_type` `VARCHAR(64)` **FK → `services.service_type`** `NOT NULL`
- `requested_governorate` `VARCHAR(100)` `NULL`
- `requested_city` `VARCHAR(100)` `NULL`
- `requested_area` `VARCHAR(150)` `NULL`
- `quoted_total_egp` `NUMERIC(10,2)` `NOT NULL`
- `top_k` `INTEGER` `NOT NULL`
- `results_json` `JSONB` `NOT NULL` *(list of `{technician_id, score, loc_tier, avg_price, bayes_rating}`)*
- `model_version` `VARCHAR(64)` `NULL`
- `created_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

#### 9. `model_artifacts`
Tracks trained ML model versions (`duration_model.joblib`, etc.) and their evaluation metrics.
- `artifact_id` `BIGSERIAL` **PK**
- `model_key` `VARCHAR(64)` `NOT NULL` (e.g., `'duration_model'`, `'rating_model_v2'`)
- `version` `VARCHAR(64)` `NOT NULL`
- `storage_uri` `TEXT` `NOT NULL`
- `metrics_json` `JSONB` `NOT NULL`
- `is_active` `BOOLEAN` `NOT NULL DEFAULT FALSE`
- `created_at` `TIMESTAMPTZ` `NOT NULL DEFAULT NOW()`

> **Conversation / Chat Storage:** **Not Applicable** for the current codebase (there is no conversational agent). If a chat assistant is added in a future phase (*Needs Confirmation*), separate `conversations` and `messages` tables would be added then.

### 3.2 Relationships & Indexes

- **Relationships:**
  - `users` **1:1** `technicians` (for technician users)
  - `users` **1:N** `jobs` (as `customer_id`) and **1:N** `job_feedback`
  - `areas` **1:N** `technicians` and **1:N** `jobs`
  - `technicians` **M:N** `services` via `technician_services`
  - `jobs` **1:1** `job_feedback`
  - `recommendation_logs` **1:N** `jobs`
- **Recommended Indexes:**
  - `idx_areas_hierarchy` on `areas(governorate, city, area)`
  - `idx_tech_location` on `technicians(governorate, city, area)` WHERE `is_available = TRUE`
  - `idx_tech_svc_lookup` on `technician_services(service_type, bayes_rating DESC)`
  - `idx_jobs_retrain` on `jobs(service_type, status, completed_at)`
  - `idx_rec_logs_created` on `recommendation_logs(created_at DESC)`

### 3.3 Database Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    USERS ||--o| TECHNICIANS : "has profile (1:1)"
    USERS ||--o{ JOBS : "requests (1:N)"
    USERS ||--o{ JOB_FEEDBACK : "submits (1:N)"
    USERS ||--o{ RECOMMENDATION_LOGS : "triggers (1:N)"

    AREAS ||--o{ TECHNICIANS : "locates (1:N)"
    AREAS ||--o{ JOBS : "service location (1:N)"

    SERVICES ||--o{ TECHNICIAN_SERVICES : "offered by (1:N)"
    TECHNICIANS ||--o{ TECHNICIAN_SERVICES : "provides (1:N)"

    SERVICES ||--o{ JOBS : "categorizes (1:N)"
    TECHNICIANS ||--o{ JOBS : "assigned to (1:N)"
    RECOMMENDATION_LOGS ||--o{ JOBS : "leads to (1:N)"

    JOBS ||--o| JOB_FEEDBACK : "receives (1:1)"

    SERVICES {
        string service_type PK
        string label_en
        string label_ar
        decimal hourly_rate_egp
        decimal commission_rate
        boolean rate_is_provisional
        boolean is_active
    }

    AREAS {
        bigint area_id PK
        string governorate
        string city
        string area
        string region
    }

    USERS {
        bigint user_id PK
        string role
        string full_name
        string email
    }

    TECHNICIANS {
        bigint technician_id PK
        bigint user_id FK
        bigint area_id FK
        string technician_name
        string governorate
        string city
        string area
        boolean is_available
    }

    TECHNICIAN_SERVICES {
        bigint technician_id PK,FK
        string service_type PK,FK
        int n_jobs
        decimal avg_rating
        decimal bayes_rating
        decimal avg_response
        decimal avg_duration
        decimal avg_price
    }

    JOBS {
        bigint job_id PK
        bigint customer_id FK
        bigint technician_id FK
        string service_type FK
        bigint area_id FK
        bigint recommendation_id FK
        decimal quoted_total_egp
        decimal actual_duration_minutes
        decimal response_time_minutes
        jsonb job_details_json
        string status
    }

    JOB_FEEDBACK {
        bigint feedback_id PK
        bigint job_id FK
        decimal final_rating
        decimal customer_satisfaction
        decimal punctuality_rating
        string predicted_sentiment_3class
    }

    RECOMMENDATION_LOGS {
        bigint recommendation_id PK
        bigint customer_id FK
        string service_type FK
        decimal quoted_total_egp
        int top_k
        jsonb results_json
    }
```

---

## 4. AI Engine Integration Requirements

1. **How the AI Engine Receives Data:**
   - **For Pricing (`pricing.quote`):** Needs `service_type` (lowercase string matching the 15 known keys) plus the loaded `duration_model.joblib` artifact (or DB-synced `hourly_rates` & `commission_rate` passed into `calculate_service_price`).
   - **For Recommendations (`recommender.recommend`):** Needs a DataFrame/list of candidate records from `technician_services` joined with `technicians` (columns: `technician_id`, `technician_name`, `service_type`, `governorate`, `city`, `area`, `n_jobs`, `avg_rating`, `avg_price`, `avg_response`, `bayes_rating`), plus `service_type`, optional `governorate`/`city`/`area`, `predicted_price` (`customer_total_egp` from `pricing.quote`), `top_k`, and `min_jobs`.
2. **How the AI Engine Returns Results:**
   - Returns synchronous JSON-serializable dictionaries/records (quote metrics + ordered list of `top_k` technicians with `score` in `[0.0, 1.0]`).
3. **User Requests & Conversations:**
   - Each pricing/recommendation request is **stateless** from the ML model's perspective. No conversational session state exists in the current code. Backend should assign a `recommendation_id` / `quote_id` and persist the request/output in `recommendation_logs`.
4. **Accessing Company Pricing & Technician Info:**
   - Currently hardcoded in `pricing.py` (`HOURLY_RATES`, `COMMISSION_RATE`) and static `models/tech_table.csv`.
   - For production, the Backend should pass live rates from `services` (or sync them on startup/refresh) and supply active technicians from `technician_services` + `technicians` (or allow the AI service read-only DB access with a TTL cache).
5. **Updating & Storing AI-Generated Results & Technician Metrics:**
   - Persist generated quotes and rankings in `recommendation_logs` and snapshot quoted amounts onto `jobs` at booking time (so future rate changes do not alter past invoices).
   - When a job completes and receives `job_feedback`, Backend (or a scheduled worker) must recompute `n_jobs`, `avg_rating`, `avg_response`, `avg_duration`, `avg_price`, and `bayes_rating` (using `PRIOR_JOBS = 10` and the service-level weighted global mean rating) in `technician_services`.
6. **Error Handling:**
   - If `pricing.quote()` raises `ValueError` (unknown service or invalid duration), return `422`.
   - If `recommend()` returns an empty DataFrame (no technicians registered for that service), return `200 OK` with `technicians: []` and an explanatory notice (matching `app.py` line 145).
   - If the AI service times out or fails to load artifacts, Backend must fail fast with `503` (or optionally fall back to cached `services.predicted_duration_min` + SQL rating sort — *Needs Confirmation*).

---

## 5. End-to-End Data Flow

### 5.1 Quote & Recommendation Flow (Implemented Core + Target Production Wiring)

```mermaid
flowchart LR
    U["User (Customer)"] --> FE["Frontend App (To Be Implemented / Replaces app.py)"]
    FE -->|"1. GET /services & /locations"| BE["Backend API (To Be Implemented)"]
    BE -->|"Query services & areas"| DB[("PostgreSQL Database (To Be Implemented)")]
    DB -->|"Reference lists"| BE
    BE -->|"JSON lists"| FE

    U -->|"2. Select service, location, top_k"| FE
    FE -->|"3. POST /api/v1/recommendations"| BE
    BE -->|"4. Fetch service rates + active technician_services"| DB
    DB -->|"Candidate pool + rates"| BE
    BE -->|"5. POST /internal/ai/recommend"| AI["Python AI Engine (pricing.py + recommender.py + duration_model.joblib)"]
    AI -->|"6. Quote + ranked top_k technicians"| BE
    BE -->|"7. Insert audit row into recommendation_logs"| DB
    BE -->|"8. JSON quote + technicians + location_fallback"| FE
    FE -->|"9. Display price range & top technicians"| U
```

### 5.2 Step-by-Step Flow

1. **Bootstrap Reference Data:** Frontend fetches active `services` and cascading `governorates -> cities -> areas` from Backend (backed by `services` and `areas` tables instead of `egypt_areas_300k.csv`).
2. **Request Quote & Recommendations:** Customer selects `service_type`, optional `governorate`/`city`/`area`, and `top_k`, and sends `POST /api/v1/recommendations`.
3. **Fetch Live Pool:** Backend validates parameters, reads `services` pricing config and active `technician_services` joined with `technicians` from the Database.
4. **AI Inference:** AI Engine runs `pricing.quote()` using `duration_model.joblib` to get `customer_total_egp`, then runs `recommender.recommend()` using `customer_total_egp` as `predicted_price`.
5. **Persist & Respond:** Backend logs the output in `recommendation_logs`, returns the quote + ranked technicians + fallback notice (`exact_area_matches` / `exact_city_matches`) to Frontend.
6. **Booking & Feedback Loop (Post-Recommendation):** Customer books via `POST /api/v1/jobs`; after completion, Technician/Backend records `actual_duration_minutes` and `response_time_minutes`, Customer submits `POST /api/v1/jobs/{job_id}/feedback`, and `technician_services` aggregates are updated for future recommendations and model retraining.

---

## 6. Environment Variables & Configuration

> **Current Status:** **No `.env` file or environment variables exist in the codebase today.** All paths (`models/duration_model.joblib`, `models/tech_table.csv`, `egypt_areas_300k.csv`) and constants (`COMMISSION_RATE = 0.15`, `PRIOR_JOBS = 10`) are hardcoded.

### 6.1 Configuration Matrix (*To Be Implemented*)

| Variable | Owner | Required | Example / Default | Purpose |
|---|---|---|---|---|
| `MODEL_DIR` | AI Team | Yes | `./models` | Directory containing `duration_model.joblib` |
| `DURATION_MODEL_PATH` | AI Team | Yes | `./models/duration_model.joblib` | Path to active duration model artifact |
| `DEFAULT_COMMISSION_RATE` | AI / Product | No | `0.15` | Fallback commission rate if not overridden by DB |
| `BAYESIAN_PRIOR_JOBS` | AI Team | No | `10` | `PRIOR_JOBS` smoothing constant for `bayes_rating` |
| `AI_SERVICE_HOST` / `PORT` | AI / Backend | Yes (if Option A) | `0.0.0.0:8001` | Bind address for Python AI microservice |
| `AI_SERVICE_URL` | Backend Team | Yes (if Option A) | `http://ai-engine:8001` | Internal URL Backend calls for inference |
| `INTERNAL_API_KEY` | Backend & AI | Yes (if Option A) | `<secret-token>` | Shared secret authenticating Backend ↔ AI calls |
| `JWT_SECRET` / `JWT_PUBLIC_KEY` | Backend Team | Yes | `<secret-or-jwks-url>` | Customer/Technician/Admin JWT verification |
| `CORS_ALLOWED_ORIGINS` | Backend Team | Yes | `https://app.san3a.example` | Allowed Frontend origins |
| `DATABASE_URL` | Database / Backend | Yes | `postgresql://user:pass@host:5432/san3a` | Primary PostgreSQL connection string |
| `DB_POOL_SIZE` | Backend / DB | No | `20` | Connection pool size |
| `TECH_CACHE_TTL_SECONDS` | Backend / AI | No | `60` | Refresh interval if technician pool is cached in memory |

*Security Rule: Never commit actual `.env` files, database passwords, JWT secrets, or API keys to Git.*

---

## 7. Team Responsibility Breakdown

### Backend Team (*To Be Implemented*)
- Build public REST API (`/services`, `/locations/*`, `/quotes`, `/recommendations`, `/jobs/*`, `/technicians/*`).
- Implement JWT authentication and RBAC (`customer`, `technician`, `admin`).
- Validate all inputs (`service_type`, location hierarchy, `top_k`, rating bounds `1..5`) and map AI/DB errors to standard HTTP status codes.
- Implement Backend ↔ AI Engine client (or host Python AI module directly), including timeouts and `503` handling.
- Update `technician_services` aggregate metrics (`n_jobs`, `avg_rating`, `bayes_rating`, `avg_response`, `avg_duration`, `avg_price`) when jobs complete / feedback is submitted.
- Store `recommendation_logs` and job quote snapshots.

### Database Team (*To Be Implemented*)
- Provision PostgreSQL database and implement all 9 tables (`services`, `areas`, `users`, `technicians`, `technician_services`, `jobs`, `job_feedback`, `recommendation_logs`, `model_artifacts`) with constraints and indexes.
- Write ETL/seed migration scripts to import:
  - 15 services & agreed rates from `pricing.py` + `app.py` labels into `services`.
  - Deduplicated Egyptian locations from `egypt_areas_300k.csv` into `areas`.
  - Initial 20,000 rows from `models/tech_table.csv` into `technicians` and `technician_services` *(only if seeding with prototype data; otherwise seed real technicians — Needs Confirmation)*.
- Implement SQL view or materialized/triggered aggregation to keep `technician_services` (`bayes_rating`, `avg_price`, etc.) accurate without locking writes.
- Configure backups, read replicas (if needed), and least-privilege DB credentials for Backend/AI services.

### AI Agent / ML Team (*Existing + Modifications Needed*)
- **Already Exists:**
  - `pricing.py` (duration prediction + pricing formulas), `recommender.py` (4-factor weighted ranking + tier fallback), `models/duration_model.joblib`, `models/tech_table.csv`, and training notebook `srs_clean_with_modeling_rating_v4.ipynb`.
- **Modifications Needed for Production Integration:**
  - Wrap `pricing.py` and `recommender.py` in a stateless FastAPI service (or clean library package) reading configuration from environment variables rather than relative file paths.
  - Decouple `pricing.py` from hardcoded `HOURLY_RATES` / `COMMISSION_RATE` so live values from `services` table can override them cleanly.
  - Decouple `recommender.py` from static `models/tech_table.csv` so it accepts live technician records from DB/Backend.
  - Confirm with product stakeholders: (a) whether `it_support` provisional rate (`120.00 EGP/hr`) is approved, and (b) whether `rating_model_v2.joblib` / `rating_model_3class.joblib` should be exposed in production.
  - Update retraining script (from notebook Sections 8–9) to read from DB (`jobs` + `job_feedback`) instead of `service_feedback_dataset_Last.csv` and remove synthetic name/area sampling.

---

## 8. Integration & Testing Checklist

- [ ] **Database Setup:** All 9 tables, constraints, and indexes created in PostgreSQL.
- [ ] **Reference Seeding:** `services` (15 rows) and `areas` (deduplicated from `egypt_areas_300k.csv`) populated.
- [ ] **Technician Seeding Decision:** Confirm whether to seed real technicians or temporary `tech_table.csv` records.
- [ ] **Provisional Rate Confirmation:** Product/Finance confirms `it_support` hourly rate (`120.00 EGP/hr`) and `15%` commission rate.
- [ ] **AI Service Wrapper:** `pricing.quote` and `recommender.recommend` exposed via FastAPI (`/internal/ai/*`) or Backend module and `/internal/ai/health` returns `200 OK`.
- [ ] **Quote Parity Test:** Verify `POST /api/v1/quotes` for `"plumbing"` matches `pricing.quote(art, "plumbing")` exactly (`hourly_rate_egp = 160.00`, `commission_rate = 0.15`).
- [ ] **Recommender Parity Test:** Verify `POST /api/v1/recommendations` produces identical `score` and ordering (`loc_tier DESC, score DESC`) as `recommender.py` on identical input data.
- [ ] **Fallback Notice Test:** Test sparse/empty `area` and `city` queries to verify tier relaxation (`area -> city -> governorate`) and empty-pool handling (`technicians: []`).
- [ ] **Feedback Loop Test:** Complete a test job (`POST /jobs` -> `PUT /jobs/{id}/status` -> `POST /jobs/{id}/feedback`) and verify `technician_services.n_jobs`, `avg_rating`, `bayes_rating`, `avg_response`, `avg_duration`, and `avg_price` update accurately.
- [ ] **Error & Security Tests:** Verify `401`/`403` on unauthenticated/unauthorized calls, `422` on invalid `service_type` or out-of-range ratings, and `503` when AI service is down.

---

## 9. Technical Recommendations & Gaps

| Category | Current State (Existing) | Gap / Issue | Recommendation | Priority |
|---|---|---|---|---|
| **Synthetic Technician Data** | `tech_table.csv` assigns random names & locations (`random_state=42`) | Not real technicians; 1 service per technician | Replace with real `technicians` + `technician_services` DB onboarding before launch | **Required** |
| **Hardcoded Pricing** | `HOURLY_RATES` & `COMMISSION_RATE = 0.15` live in `pricing.py` | Updating rates requires code deployment; `it_support` (`120.00`) is provisional | Move rates to `services` DB table and pass into `calculate_service_price()` | **Required** |
| **Static Model Limitation** | `duration_model.joblib` uses `service_type` only (`R2 = 0.565`, `MAE = 24.97 min`) | Cannot distinguish small vs. large jobs (e.g., 1 tap vs. full bathroom) | Collect `job_details_json` (problem type, units, size, difficulty) in `jobs` table and retrain after a few thousand real jobs | **Required (Phase 2)** |
| **No API / Concurrency Layer** | Only `app.py` (Streamlit) exists | Cannot serve mobile/web clients or handle concurrent transactions safely | Wrap AI engine in FastAPI (with `uvicorn` workers) behind Backend API | **Required** |
| **Unused Rating Models** | `rating_model*.joblib` require 11 post-job sub-ratings | Cannot predict ratings before a job happens | Keep offline for analytics/audit, or optionally use `rating_model_3class` for post-job sentiment tagging (*Needs Confirmation*) | **Optional** |
| **Outlier / Scaling Consistency** | Notebook clips `job_duration_minutes` per service at `Q3 + 1.5*IQR` | Live `avg_duration` in DB could be skewed by forgotten timers | Apply per-service duration sanity caps when aggregating `technician_services.avg_duration` | **Recommended** |
| **Data & Repo Hygiene** | Large CSVs (`~100 MB` total) and `models/` sit in root directory | Raw CSVs should not live in production app containers | Store raw CSVs and model artifacts in object storage (S3/GCS/MinIO), not in the Backend Git repo | **Recommended** |
