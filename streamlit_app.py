"""
AIMLCZG546 - Software Engineering for Machine Learning
Assignment I | Section 2.3 - Pattern Implementation (Streamlit Application)
Domain: Smart Retail Dynamic Pricing & Demand Forecasting Engine
Group No: 14

Run with: streamlit run streamlit_app.py

This single application wraps both patterns:
  1. Pipe-and-Filter  (Filter, Pipeline, 5 concrete filters)
  2. Layered "Microservices" (ModelRepository, PricingService,
     InferenceController, MonitoringService) - implemented here as
     independently-interfaced service classes orchestrated within one
     deployable Streamlit process. Each class keeps the exact same
     boundaries and JSON contracts as the standalone-service design in
     Section 2.1, so they could be physically split into separate
     containers/ports later without changing any internal logic.
"""

import streamlit as st
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
import json
import datetime

# ------------------------------------------------------------
# PATTERN 1: PIPE-AND-FILTER
# ------------------------------------------------------------

class Filter(ABC):
    @abstractmethod
    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        ...

    def __repr__(self):
        return self.__class__.__name__


class Pipeline:
    def __init__(self, filters=None):
        self.filters = filters or []

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        for f in self.filters:
            df = f.execute(df)
        return df


class MissingValueImputerFilter(Filter):
    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.dropna(subset=["store_id", "product_id"])
        for col in ["base_price", "units_sold", "competitor_price"]:
            if col in df.columns and df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        return df


class OutlierRemovalFilter(Filter):
    def _iqr_cap(self, series):
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        return series.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in ["units_sold", "base_price"]:
            if col in df.columns and len(df) > 3:
                df[col] = self._iqr_cap(df[col])
        return df


class FeatureEngineeringFilter(Filter):
    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df["day_of_week"] = df["date"].dt.day_name()
            df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)
        else:
            df["day_of_week"], df["is_weekend"] = "Unknown", 0

        df["promo_flag"] = (df["promotional_index"] > 0).astype(int) \
            if "promotional_index" in df.columns else 0

        df["price_change_pct"] = (
            (df["base_price"] - df.groupby(["store_id", "product_id"])["base_price"]
             .transform("first")) / df.groupby(["store_id", "product_id"])["base_price"].transform("first")
        ).fillna(0)

        df = df.sort_values(["store_id", "product_id", "date"]) if "date" in df.columns else df
        df["lag_units_7d"] = df.groupby(["store_id", "product_id"])["units_sold"].shift(1).fillna(df["units_sold"])
        df["roll_mean_7d"] = df.groupby(["store_id", "product_id"])["units_sold"] \
            .transform(lambda s: s.rolling(3, min_periods=1).mean())
        df["comp_price_diff_pct"] = (
            (df["base_price"] - df["competitor_price"]) / df["competitor_price"]
        ).replace([np.inf, -np.inf], 0).fillna(0)
        return df


class NormalisationFilter(Filter):
    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in ["price_change_pct", "comp_price_diff_pct", "lag_units_7d", "roll_mean_7d"]:
            if col in df.columns:
                mean, std = df[col].mean(), df[col].std(ddof=0)
                df[f"{col}_scaled"] = 0.0 if (std == 0 or np.isnan(std)) else (df[col] - mean) / std
        for col in ["is_weekend", "promo_flag"]:
            if col in df.columns:
                mn, mx = df[col].min(), df[col].max()
                df[f"{col}_scaled"] = 0.0 if mx == mn else (df[col] - mn) / (mx - mn)
        return df


class EncoderFilter(Filter):
    def execute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        cat_cols = [c for c in ["store_id", "product_id", "day_of_week"] if c in df.columns]
        return pd.get_dummies(df, columns=cat_cols, prefix=cat_cols)


# ------------------------------------------------------------
# PATTERN 2: SERVICE LAYER (logical microservices, single process)
# ------------------------------------------------------------

class ModelRepository:
    def __init__(self):
        self.xgb_weights = {"intercept": -1.2, "comp_price_diff_pct": -1.9,
                             "price_change_pct": -0.8, "promo_flag": -0.35}
        self.lstm_weights = {"base_demand": 120.0, "lag_units_7d_coef": 0.55, "promo_uplift_pct": 0.30}

    def get_elasticity_model(self):
        return self.xgb_weights

    def get_demand_model(self):
        return self.lstm_weights


class PricingService:
    def __init__(self, model_repository: ModelRepository):
        self.models = model_repository
        self.pipeline = Pipeline([
            MissingValueImputerFilter(), OutlierRemovalFilter(),
            FeatureEngineeringFilter(), NormalisationFilter(), EncoderFilter(),
        ])

    def _predict_elasticity(self, row):
        w = self.models.get_elasticity_model()
        return round(w["intercept"] + w["comp_price_diff_pct"] * row.get("comp_price_diff_pct", 0)
                     + w["price_change_pct"] * row.get("price_change_pct", 0)
                     + w["promo_flag"] * row.get("promo_flag", 0), 3)

    def _predict_demand(self, row):
        w = self.models.get_demand_model()
        demand = w["base_demand"] + w["lag_units_7d_coef"] * row.get("lag_units_7d", 0)
        if row.get("promo_flag", 0) == 1:
            demand *= (1 + w["promo_uplift_pct"])
        return round(demand, 1)

    def _recommend_price(self, base_price, elasticity):
        adjustment = np.clip(-elasticity * 0.01, -0.05, 0.05)
        return round(base_price * (1 + adjustment), 2)

    def score(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        featured = self.pipeline.run(raw_df).sort_index()
        results = []
        for i, row in featured.iterrows():
            elasticity = self._predict_elasticity(row)
            demand = self._predict_demand(row)
            price = self._recommend_price(raw_df.loc[i, "base_price"], elasticity)
            results.append({
                "transaction_id": raw_df.loc[i, "transaction_id"],
                "predicted_elasticity": elasticity,
                "recommended_price": price,
                "predicted_demand": demand,
            })
        return pd.DataFrame(results)


class InferenceController:
    def __init__(self, pricing_service: PricingService):
        self.pricing_service = pricing_service

    def handle_request(self, json_payload: str) -> str:
        records = json.loads(json_payload)
        if isinstance(records, dict):
            records = [records]
        df = pd.DataFrame(records)
        result_df = self.pricing_service.score(df)
        return result_df.to_json(orient="records", indent=2)


class MonitoringService:
    PSI_ALERT_THRESHOLD = 0.2

    def __init__(self, reference_distribution: np.ndarray, n_bins: int = 5):
        self.bin_edges = np.quantile(reference_distribution, np.linspace(0, 1, n_bins + 1))
        self.bin_edges[0], self.bin_edges[-1] = -np.inf, np.inf
        self.reference_pct = self._bin_percentages(reference_distribution)

    def _bin_percentages(self, values):
        counts, _ = np.histogram(values, bins=self.bin_edges)
        counts = np.where(counts == 0, 1e-4, counts)
        return counts / counts.sum()

    def compute_psi(self, live_values):
        live_pct = self._bin_percentages(live_values)
        return round(float(np.sum((live_pct - self.reference_pct) * np.log(live_pct / self.reference_pct))), 4)

    def check_drift(self, feature_name, live_values):
        psi = self.compute_psi(live_values)
        drift = psi > self.PSI_ALERT_THRESHOLD
        return {"feature": feature_name, "psi": psi, "threshold": self.PSI_ALERT_THRESHOLD,
                "drift_detected": drift,
                "action": "ALERT + trigger retraining pipeline" if drift else "No action (within stable range)"}


# ------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------

st.set_page_config(page_title="Smart Retail Dynamic Pricing Engine", layout="wide")
st.title("Smart Retail Dynamic Pricing & Demand Forecasting Engine")
st.caption("AIMLCZG546 · Assignment I · Group 14 · Section 2.3 Pattern Implementation")

if "model_repo" not in st.session_state:
    st.session_state.model_repo = ModelRepository()
    st.session_state.pricing_service = PricingService(st.session_state.model_repo)
    st.session_state.controller = InferenceController(st.session_state.pricing_service)
    np.random.seed(42)
    st.session_state.reference_dist = np.random.normal(loc=0.02, scale=0.03, size=500)
    st.session_state.monitoring_service = MonitoringService(st.session_state.reference_dist)

tab1, tab2 = st.tabs(["Pricing Engine (API Gateway + Inference Service)", "Monitoring Service (Drift Detection)"])

with tab1:
    st.subheader("Submit a Transaction")
    col1, col2, col3 = st.columns(3)
    with col1:
        transaction_id = st.text_input("Transaction ID", "TXN1001")
        store_id = st.text_input("Store ID", "S042")
        product_id = st.text_input("Product ID", "SKU4821")
    with col2:
        base_price = st.number_input("Base Price (INR)", value=54999.0, step=100.0)
        competitor_price = st.number_input("Competitor Price (INR)", value=53999.0, step=100.0)
        units_sold = st.number_input("Units Sold (last period)", value=8, step=1)
    with col3:
        promotional_index = st.selectbox("Promotional Index", [0, 1], index=0)
        txn_date = st.date_input("Date", datetime.date(2026, 7, 1))

    if st.button("Run Pricing Engine", type="primary"):
        payload = [{
            "transaction_id": transaction_id, "store_id": store_id, "product_id": product_id,
            "base_price": base_price, "competitor_price": competitor_price,
            "promotional_index": promotional_index, "units_sold": units_sold,
            "date": txn_date.isoformat(),
        }]
        json_output = st.session_state.controller.handle_request(json.dumps(payload))
        result = json.loads(json_output)[0]

        st.success("InferenceController (API Gateway) response received")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Elasticity", result["predicted_elasticity"])
        m2.metric("Recommended Price", f"₹{result['recommended_price']:,.2f}")
        m3.metric("Predicted Demand (units/wk)", result["predicted_demand"])

        with st.expander("Raw JSON response"):
            st.code(json_output, language="json")

with tab2:
    st.subheader("Monitoring Service — PSI Drift Check on comp_price_diff_pct")
    st.write("Reference distribution built from 500 historical (training-time) transactions.")
    drift_level = st.slider(
        "Simulate live traffic shift (mean comp_price_diff_pct)",
        min_value=0.0, max_value=0.20, value=0.02, step=0.01,
    )
    if st.button("Run Drift Check"):
        live_sample = np.random.normal(loc=drift_level, scale=0.03, size=100)
        result = st.session_state.monitoring_service.check_drift("comp_price_diff_pct", live_sample)

        if result["drift_detected"]:
            st.error(f"DRIFT DETECTED — PSI = {result['psi']} (threshold {result['threshold']})")
        else:
            st.success(f"Stable — PSI = {result['psi']} (threshold {result['threshold']})")

        st.code(json.dumps(result, indent=2), language="json")

st.divider()
st.caption(
    "Implementation note: InferenceController, PricingService, ModelRepository, and MonitoringService "
    "are implemented as independently-interfaced classes with the same JSON contracts and responsibility "
    "boundaries defined in Section 2.1. For this assignment they are orchestrated within one Streamlit "
    "process rather than deployed as three separate networked services on ports 8000/8001/8002."
)
