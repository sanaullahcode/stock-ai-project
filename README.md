<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,100:22C55E&height=210&section=header&text=AI%20STOCK%20PREDICTION&fontSize=48&fontColor=ffffff&desc=Machine%20learning%20forecasting%20with%20a%20live%20market%20dashboard&descAlignY=68&fontAlignY=38" alt="AI Stock Market Prediction System" width="100%">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=18&pause=1200&color=22C55E&center=true&vCenter=true&width=760&lines=Linear+Regression+%2B+Random+Forest+ensemble;18+technical+indicators+from+2+years+of+data;7+to+30+day+price+forecasting;Dashboard%2C+chatbot+and+portfolio+tracker" alt="typing">

<br>

![python](https://img.shields.io/badge/python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![ml](https://img.shields.io/badge/ML-ensemble-22C55E?style=for-the-badge)
![indicators](https://img.shields.io/badge/indicators-18-0EA5E9?style=for-the-badge)
![horizon](https://img.shields.io/badge/forecast-7--30%20days-F59E0B?style=for-the-badge)
![status](https://img.shields.io/badge/status-final%20year%20project-6366F1?style=for-the-badge)

**Final Year Project** · Department of Software Engineering · 2025

[Overview](#overview) · [Features](#features) · [ML pipeline](#ml-pipeline) · [Run it](#run-it) · [Team](#team) · [Disclaimer](#disclaimer)

</div>

---

## Overview

The AI Stock Market Prediction System forecasts stock prices with machine learning and presents the result in one web dashboard. It downloads two years of historical prices, converts them into 18 technical indicators, and blends two regression models into a single forecast for the next 7 to 30 days.

Around the model sits a complete product: live charts, a market overview, a news feed, a rule-based NLP chatbot for questions about stocks, and a portfolio tracker with profit and loss.

## Features

| Module | What it does |
|---|---|
| **Price prediction** | Predicts stock prices with a Linear Regression and Random Forest ensemble |
| **Forecasting** | Projects prices 7 to 30 days ahead |
| **Dashboard** | Real-time stock dashboard with interactive charts |
| **Live ticker** | Scrolling ticker of current prices |
| **Market overview** | S&P 500, NASDAQ and Dow Jones at a glance |
| **AI chatbot** | NLP-powered assistant for stock questions |
| **Portfolio tracker** | Track holdings with profit and loss (P&L) |
| **News feed** | Latest market news in the dashboard |

## ML pipeline

```mermaid
flowchart LR
  D[("Yahoo Finance API<br/>2 years of history")] --> F["Feature engineering<br/>18 technical indicators"]
  F --> S["Train and test split"]
  S --> LR["Linear Regression"]
  S --> RF["Random Forest"]
  LR -->|weight 40 percent| E{{"Weighted ensemble"}}
  RF -->|weight 60 percent| E
  E --> P["7 to 30 day forecast"]
  E --> M["Evaluation<br/>MAE, RMSE, R2"]
  P --> UI["Web dashboard"]
  classDef data fill:#0c2a3a,stroke:#0EA5E9,color:#fff
  classDef model fill:#0b2e1a,stroke:#22C55E,color:#fff
  classDef out fill:#3a2a0b,stroke:#F59E0B,color:#fff
  class D,F,S data
  class LR,RF,E model
  class P,M,UI out
```

| Stage | Detail |
|---|---|
| **Data** | Yahoo Finance API, 2 years of historical prices |
| **Features** | 18 technical indicators including moving averages (MA), RSI and Bollinger Bands |
| **Models** | Linear Regression (40%) combined with Random Forest (60%) |
| **Why an ensemble** | The linear model captures the overall trend, the forest captures non-linear patterns. Blending reduces the weakness of each one alone |
| **Metrics** | MAE, RMSE and R2 score |

Final prediction = 0.40 x Linear Regression + 0.60 x Random Forest

<!-- Add your measured results here after evaluation:
| Stock | MAE | RMSE | R2 |
|---|---|---|---|
-->

## Run it

```bash
git clone https://github.com/<your-username>/stock-ai-project.git
cd stock-ai-project

# optional but recommended
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open your browser at **http://localhost:5000**

An internet connection is needed because price data and news are fetched live.

## Team

| Name | MIS ID | Role |
|---|---|---|
| **Sana Ullah** | 42051 | Lead Developer, ML Model |
| **Hasna Ishtiaq** | 42013 | ML Engineer, Feature Engineering |
| **Jaweria Shakoor** | -- | Frontend, UI, Portfolio |

## Disclaimer

This project was built for education and research as a final year project. Predictions come from statistical models trained on past prices and are **not financial advice**. Markets are uncertain, so do not make real investment decisions based on this system.

---

<div align="center">

Department of Software Engineering · 2025

</div>
