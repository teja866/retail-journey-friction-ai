# Retail Journey Friction & Recovery AI (`retail-journey-friction-ai`)

![Retail Journey Friction & Recovery AI Cover](assets/cover.png)

🚀 **Live Deployed App:** [Launch Retail Journey Friction & Recovery AI on Streamlit](https://retail-journey-friction-ai-34ncaf3d2nahb6aldmipkh.streamlit.app/)

An interactive **Streamlit** dashboard and 7-model Machine Learning / NLP / Reinforcement Learning pipeline that detects e-commerce customer journey friction across clickstream, checkout, payment, delivery, and support chat data, predicts abandonment/return risk, explains root causes, and recommends recovery actions.

---

## What Was Done in This Project

- **Multi-Modal Pipeline (`FR-1` to `FR-9`):** End-to-end ingestion, SHA-256 PII masking, sequential journey tracking, anomaly detection, clustering, chat sentiment/intent analysis, ensemble risk prediction, explainability, and contextual bandit recovery recommendations in [`app.py`](app.py).
- **Organized Dataset Structure:** Moved the sample CSV datasets into [`data/`](data/) (`data/clickstream_orders.csv` and `data/chat_transcripts.csv`) so they load automatically by default and can also be uploaded directly via the sidebar.
- **Path & Deployment Resilience:** Updated `fr1_collect_customer_data` to resolve CSV paths relative to both the working directory and `__file__` (`data/` with root fallback), and added Streamlit Cloud-ready dependencies in [`requirements.txt`](requirements.txt) using the built-in lightweight fallbacks for PyTorch/Transformers so deployment stays fast and within Streamlit Community Cloud memory limits.
- **Enterprise White Theme:** Added [`.streamlit/config.toml`](.streamlit/config.toml) (`base = "light"`, `#FFFFFF` canvas, `#F8FAFC` sidebar, `#111827` text, `#2563EB` accent) and configured Plotly charts with `template="plotly_white"`.
- **Responsive Layout & UI Polish:** Tuned wide-mode container padding, equal-height column cards, non-truncating action buttons, clean two-line chart headers with non-overlapping legends, `width="stretch"` sizing, and `float` precision formatting (`:.1f%`) on probability metrics.

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml               # Light/white Streamlit theme configuration
├── data/
│   ├── clickstream_orders.csv    # 20 retail session clickstream & order records
│   └── chat_transcripts.csv      # 20 matching customer support chat transcripts
├── app.py                        # Main Streamlit application & 7-model ML pipeline
├── chat_transcripts.json         # JSON mirror of chat transcripts
├── requirements.txt              # Python dependencies for local & Streamlit Cloud
├── .gitignore
└── README.md
```

---

## 7-Model ML, NLP & RL Stack

| Stage | Model / Technique | Purpose |
| :--- | :--- | :--- |
| **FR-1 & FR-2** | Pandas + `hashlib` (SHA-256) | Dual-CSV ingestion, deduplication, PII masking (`ANON_*`), feature engineering |
| **FR-3** | **PyTorch LSTM** *(with NumPy recurrent fallback)* | Sequential 4-step journey tracking (`Discovery → Cart → Shipping → Payment`) |
| **FR-4** | **Isolation Forest** (`scikit-learn`) | Unsupervised behavioral anomaly detection |
| **FR-4** | **K-Means Clustering** (`scikit-learn`) | Behavioral friction segmentation (`4` clusters) & stakeholder routing |
| **FR-5** | **DistilBERT** (`transformers`) *(with TF-IDF + Logistic Regression fallback)* | Customer chat sentiment analysis & friction intent classification |
| **FR-6** | **Random Forest + XGBoost** | Soft-voting ensemble risk scoring (`55%` XGBoost + `45%` Random Forest) |
| **FR-7** | **Feature Attribution** | Local SHAP-style driver identification & natural-language risk explanations |
| **FR-8** | **Contextual Bandits** (`LinUCB`-style matrix recommender) | Selects optimal recovery action, automation channel, and drafted message |
| **FR-9** | **Streamlit + Plotly** | Interactive 3-tab dashboard (Journey Inspector, Cluster Analytics, Governance Audit) |

---

## Required Libraries

Core dependencies (defined in [`requirements.txt`](requirements.txt) for fast local & Streamlit Community Cloud setup):
- `streamlit>=1.50.0`
- `pandas>=2.0.0`
- `numpy>=1.26.0`
- `plotly>=5.20.0`
- `scikit-learn>=1.4.0`
- `xgboost>=2.0.0`

**Optional deep learning dependencies (for local/high-RAM environments):**
- `torch` and `transformers` — when installed, FR-3 uses PyTorch `nn.LSTM` and FR-5 downloads `distilbert-base-uncased-finetuned-sst-2-english`. When omitted (such as on Streamlit Community Cloud's free tier), `app.py` automatically uses its built-in NumPy recurrent transition and TF-IDF + Logistic Regression backends with no code changes required.

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/teja866/retail-journey-friction-ai.git
   cd retail-journey-friction-ai
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install required libraries:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional: `pip install torch transformers` if you want the full PyTorch LSTM and DistilBERT transformer backends locally.)*

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. Open the URL printed in your terminal (usually `http://localhost:8501`). You can inspect the preloaded data from `data/` or upload custom CSVs from the sidebar.

---

## How to Use the Datasets

### 1. Default Preloaded Mode
- Out of the box, the app automatically loads [`data/clickstream_orders.csv`](data/clickstream_orders.csv) and [`data/chat_transcripts.csv`](data/chat_transcripts.csv) (`20` retail sessions: `SES_901`–`SES_920`) on startup.
- Use the **Select Session** dropdown in **Tab 1** to inspect any session's journey trajectory, NLP feedback theme, ensemble risk score, explanation, and recommended recovery action.

### 2. Uploading Datasets in the Web App (Sidebar)
You can test with the sample files in `data/` or your own custom CSV files via the left sidebar (**FR-1: Data Ingestion**):
1. Click **Browse files** under **Upload Clickstream & Orders (.csv)** and select [`data/clickstream_orders.csv`](data/clickstream_orders.csv) (or your own orders CSV).
2. *(Optional)* Click **Browse files** under **Upload Chat Transcripts (.csv)** and select [`data/chat_transcripts.csv`](data/chat_transcripts.csv) (or your own chats CSV). If omitted, sessions default to `"No chat interaction."`.
3. The dashboard automatically runs the 7-model pipeline (`FR-2` → `FR-8`) and refreshes all KPI cards, charts, and tables.

### 3. Expected CSV Schemas (for Custom Datasets)
- **Clickstream & Orders CSV (`clickstream_orders.csv`)** — required columns:
  `raw_customer_id`, `customer_first_name`, `session_id`, `product`, `category`, `cart_value_inr`, `pages_viewed`, `time_on_checkout_sec`, `pincode`, `delivery_eta_days`, `payment_method`, `payment_status`, `order_status`
- **Chat Transcripts CSV (`chat_transcripts.csv`)** — required columns:
  `session_id`, `chat_transcript` (joined to orders via `session_id`)

---

## Deploying on Streamlit Community Cloud

**Live Deployment:** [https://retail-journey-friction-ai-34ncaf3d2nahb6aldmipkh.streamlit.app/](https://retail-journey-friction-ai-34ncaf3d2nahb6aldmipkh.streamlit.app/)

1. Push this repository to GitHub (`https://github.com/teja866/retail-journey-friction-ai.git`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select:
   - **Repository:** `teja866/retail-journey-friction-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!**
   - Streamlit Community Cloud automatically installs [`requirements.txt`](requirements.txt), applies [`.streamlit/config.toml`](.streamlit/config.toml), and loads [`data/clickstream_orders.csv`](data/clickstream_orders.csv) and [`data/chat_transcripts.csv`](data/chat_transcripts.csv).
