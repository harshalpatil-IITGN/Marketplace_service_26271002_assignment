"""
MarketLane Service Recovery Project - Full Artifacts Generation Script
Covers: Data quality audits, base table creation, target construction,
historical feature engineering, statistical testing, model fitting (Baseline,
Model 1 Statsmodels Logit MLE, Model 2 Parsimonious Logit), evaluation, and artifact exports.
"""

import os
import sys
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import scipy.stats as stats
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    brier_score_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure directories exist
data_dir = Path("data")
artifacts_dir = Path("artifacts")
artifacts_dir.mkdir(exist_ok=True, parents=True)

print("=" * 70)
print("MARKETLANE REPEAT-PURCHASE & SERVICE RECOVERY PIPELINE")
print("=" * 70)

# ==============================================================================
# 1. LOAD RAW DATA
# ==============================================================================
t0 = time.time()
print("\n[1/7] Loading all 10 raw relational tables...")

customers = pd.read_csv(data_dir / "customers.csv", parse_dates=["registered_at"])
warehouses = pd.read_csv(data_dir / "warehouses.csv", parse_dates=["opened_at"])
products = pd.read_csv(data_dir / "products.csv", parse_dates=["introduced_at"])
orders = pd.read_csv(data_dir / "orders.csv", parse_dates=["placed_at", "status_updated_at"])
order_items = pd.read_csv(data_dir / "order_items.csv")
deliveries = pd.read_csv(data_dir / "deliveries.csv", parse_dates=["shipped_at", "promised_delivery_at", "delivered_at"])
app_sessions_raw = pd.read_csv(data_dir / "app_sessions.csv", parse_dates=["started_at"])
support_tickets = pd.read_csv(data_dir / "support_tickets.csv", parse_dates=["opened_at", "resolved_at"])
customer_feedback = pd.read_csv(data_dir / "customer_feedback.csv", parse_dates=["submitted_at"])
service_outreach = pd.read_csv(data_dir / "service_outreach.csv", parse_dates=["contacted_at"])

print(f"Loaded raw data in {time.time() - t0:.2f}s.")

# Deduplicate app_sessions
dup_count = app_sessions_raw["session_id"].duplicated().sum()
app_sessions = app_sessions_raw.drop_duplicates(subset=["session_id"]).copy()
print(f"app_sessions: Deduplicated {dup_count} exact duplicate session rows. Clean rows: {len(app_sessions):,}.")

# ==============================================================================
# 2. GENERATE VISUAL ER DIAGRAM
# ==============================================================================
print("\n[2/7] Generating visual ER Diagram...")

def generate_er_diagram(output_path):
    fig, ax = plt.subplots(figsize=(14, 9), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#ffffff")

    tables = {
        "customers": {
            "pos": (0.8, 6.8),
            "size": (3.0, 2.4),
            "pk": "customer_id (PK)",
            "fields": ["registered_at", "city", "acquisition_channel", "age_band", "signup_device", "home_warehouse_id (FK)"],
            "color": "#1f77b4"
        },
        "warehouses": {
            "pos": (0.8, 3.2),
            "size": (3.0, 1.8),
            "pk": "warehouse_id (PK)",
            "fields": ["city", "capacity_band", "opened_at"],
            "color": "#2ca02c"
        },
        "orders": {
            "pos": (5.2, 5.0),
            "size": (3.4, 3.4),
            "pk": "order_id (PK)",
            "fields": ["customer_id (FK)", "placed_at", "warehouse_id (FK)", "channel", "order_status", "status_updated_at", "shipping_fee_inr", "payment_method"],
            "color": "#d62728"
        },
        "order_items": {
            "pos": (9.8, 6.6),
            "size": (3.2, 2.2),
            "pk": "order_item_id (PK)",
            "fields": ["order_id (FK)", "sku (FK)", "quantity", "unit_price_inr", "line_total_inr"],
            "color": "#9467bd"
        },
        "products": {
            "pos": (9.8, 3.6),
            "size": (3.2, 2.2),
            "pk": "sku (PK)",
            "fields": ["category", "product_name", "list_price_inr", "brand_tier", "introduced_at"],
            "color": "#8c564b"
        },
        "deliveries": {
            "pos": (5.2, 1.0),
            "size": (3.4, 2.4),
            "pk": "delivery_id (PK)",
            "fields": ["order_id (FK, 1:1)", "shipped_at", "promised_delivery_at", "delivered_at", "days_late", "carrier"],
            "color": "#e377c2"
        },
        "support_tickets": {
            "pos": (0.8, 0.4),
            "size": (3.0, 2.2),
            "pk": "ticket_id (PK)",
            "fields": ["customer_id (FK)", "order_id (FK)", "opened_at", "issue_type", "resolved_at", "resolution_status"],
            "color": "#ff7f0e"
        },
        "customer_feedback": {
            "pos": (9.8, 0.6),
            "size": (3.2, 2.0),
            "pk": "feedback_id (PK)",
            "fields": ["order_id (FK)", "customer_id (FK)", "submitted_at", "rating_1_to_5"],
            "color": "#bcbd22"
        },
        "app_sessions": {
            "pos": (0.2, 9.3),
            "size": (3.6, 0.6),
            "pk": "session_id (PK)",
            "fields": ["customer_id (FK), started_at, add_to_cart_events, ..."],
            "color": "#17becf"
        },
        "service_outreach": {
            "pos": (4.8, 9.3),
            "size": (3.8, 0.6),
            "pk": "outreach_id (PK)",
            "fields": ["customer_id (FK), contacted_at, reason, channel, contact_result"],
            "color": "#7f7f7f"
        }
    }

    for name, info in tables.items():
        x, y = info["pos"]
        w, h = info["size"]
        color = info["color"]
        # Header box
        header_rect = patches.FancyBboxPatch((x, y + h - 0.45), w, 0.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                             facecolor=color, edgecolor="black", linewidth=1.2)
        ax.add_patch(header_rect)
        ax.text(x + w / 2, y + h - 0.22, name.upper(), color="white", fontsize=10, fontweight="bold",
                ha="center", va="center")

        # Body box
        body_rect = patches.FancyBboxPatch((x, y), w, h - 0.45, boxstyle="square,pad=0.02",
                                           facecolor="#ffffff", edgecolor="black", linewidth=1.2)
        ax.add_patch(body_rect)

        # Content text
        text_lines = [f"PK: {info['pk']}"] + info["fields"]
        content_str = "\n".join(text_lines)
        ax.text(x + 0.12, y + h - 0.6, content_str, color="#222222", fontsize=7.5,
                va="top", ha="left", family="monospace")

    # Connectors
    # customers -> orders
    ax.annotate("", xy=(5.2, 7.2), xytext=(3.8, 7.8),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5, connectionstyle="arc3,rad=-0.1"))
    ax.text(4.4, 7.7, "1:N", fontsize=9, fontweight="bold", color="#333333")

    # warehouses -> orders
    ax.annotate("", xy=(5.2, 5.8), xytext=(3.8, 4.2),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5, connectionstyle="arc3,rad=0.1"))
    ax.text(4.3, 5.2, "1:N", fontsize=9, fontweight="bold", color="#333333")

    # orders -> order_items
    ax.annotate("", xy=(9.8, 7.7), xytext=(8.6, 7.2),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5, connectionstyle="arc3,rad=-0.1"))
    ax.text(9.1, 7.6, "1:N", fontsize=9, fontweight="bold", color="#333333")

    # products -> order_items
    ax.annotate("", xy=(11.4, 6.6), xytext=(11.4, 5.8),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    ax.text(11.55, 6.1, "1:N", fontsize=9, fontweight="bold", color="#333333")

    # orders -> deliveries
    ax.annotate("", xy=(6.9, 3.4), xytext=(6.9, 5.0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
    ax.text(7.05, 4.1, "1:1", fontsize=9, fontweight="bold", color="#333333")

    # orders -> support_tickets
    ax.annotate("", xy=(3.8, 1.8), xytext=(5.2, 5.2),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5, connectionstyle="arc3,rad=0.2"))
    ax.text(4.3, 3.0, "1:N", fontsize=9, fontweight="bold", color="#333333")

    # orders -> customer_feedback
    ax.annotate("", xy=(9.8, 1.8), xytext=(8.6, 5.2),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5, connectionstyle="arc3,rad=-0.2"))
    ax.text(9.2, 3.0, "1:1", fontsize=9, fontweight="bold", color="#333333")

    plt.title("MarketLane Relational Schema & Entity Relationships\n(Grain: Customer x Month Prediction at Start of Month)",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved ER diagram to: {output_path}")

generate_er_diagram(artifacts_dir / "er_diagram.png")

# ==============================================================================
# 3. BUILD CUSTOMER-MONTH MODELLING TABLE & TARGETS
# ==============================================================================
print("\n[3/7] Building eligible customer x prediction-month base table (18 months)...")
t1 = time.time()

# Pre-calculate order merchandise line total
order_rev = order_items.groupby("order_id")["line_total_inr"].sum().reset_index()
orders_ext = orders.merge(order_rev, on="order_id", how="left")
orders_ext["line_total_inr"] = orders_ext["line_total_inr"].fillna(0.0)

# Merge delivery info with order customer
deliv_ext = deliveries.merge(orders[["order_id", "customer_id"]], on="order_id", how="inner")

prediction_months = pd.date_range("2024-07-01", "2025-12-01", freq="MS")
all_records = []

for m in prediction_months:
    cutoff = m
    next_m = m + pd.DateOffset(months=1)
    month_str = m.strftime("%Y-%m")

    # 1. Eligible customers: registered strictly before cutoff
    el_cust = customers[customers["registered_at"] < cutoff][
        ["customer_id", "registered_at", "city", "acquisition_channel", "age_band", "signup_device", "home_warehouse_id"]
    ].copy()
    el_cust["prediction_month"] = month_str

    # 2. Retrospective Targets for month m
    q_orders = orders_ext[
        (orders_ext["placed_at"] >= cutoff) &
        (orders_ext["placed_at"] < next_m) &
        (orders_ext["order_status"] == "DELIVERED")
    ]
    tgt_agg = q_orders.groupby("customer_id").agg(
        purchase_frequency=("order_id", "count"),
        purchase_amount=("line_total_inr", "sum")
    ).reset_index()
    tgt_agg["purchased"] = 1

    m_base = el_cust.merge(tgt_agg, on="customer_id", how="left")
    m_base["purchased"] = m_base["purchased"].fillna(0).astype(int)
    m_base["purchase_frequency"] = m_base["purchase_frequency"].fillna(0).astype(int)
    m_base["purchase_amount"] = m_base["purchase_amount"].fillna(0.0)

    # 3. Leakage-safe Historical Features strictly before cutoff
    c6m = cutoff - pd.DateOffset(months=6)
    c3m = cutoff - pd.DateOffset(months=3)
    c1m = cutoff - pd.DateOffset(months=1)

    # Purchase History
    h_ord = orders_ext[
        (orders_ext["placed_at"] < cutoff) &
        (orders_ext["status_updated_at"] < cutoff) &
        (orders_ext["order_status"] == "DELIVERED")
    ]
    h_ord_6m = h_ord[h_ord["placed_at"] >= c6m]
    p_6m = h_ord_6m.groupby("customer_id").agg(
        orders_prev_6m=("order_id", "count"),
        spend_prev_6m=("line_total_inr", "sum")
    ).reset_index()
    p_6m["avg_basket_value_prev_6m"] = p_6m["spend_prev_6m"] / p_6m["orders_prev_6m"]

    # Days since last order
    last_ord = h_ord.groupby("customer_id")["placed_at"].max().reset_index()
    last_ord["days_since_last_order"] = (cutoff - last_ord["placed_at"]).dt.total_seconds() / 86400.0
    last_ord["has_prior_purchase"] = 1

    # Fulfilment Experience (prior 3 months)
    h_del_3m = deliv_ext[(deliv_ext["delivered_at"] < cutoff) & (deliv_ext["delivered_at"] >= c3m)]
    f_3m = h_del_3m.groupby("customer_id").agg(
        late_deliveries_prev_3m=("days_late", lambda x: (x > 0).sum()),
        avg_days_late_prev_3m=("days_late", "mean")
    ).reset_index()

    # Cumulative late delivery rate
    h_del_all = deliv_ext[deliv_ext["delivered_at"] < cutoff]
    f_all = h_del_all.groupby("customer_id").agg(
        total_delivered=("order_id", "count"),
        total_late=("days_late", lambda x: (x > 0).sum())
    ).reset_index()
    f_all["hist_late_delivery_rate"] = f_all["total_late"] / f_all["total_delivered"]

    # Support Tickets
    h_tick_3m = support_tickets[(support_tickets["opened_at"] < cutoff) & (support_tickets["opened_at"] >= c3m)]
    t_3m = h_tick_3m.groupby("customer_id").size().reset_index(name="tickets_prev_3m")

    # Unresolved tickets active at cutoff
    unres_tick = support_tickets[
        (support_tickets["opened_at"] < cutoff) &
        ((support_tickets["resolved_at"].isna()) | (support_tickets["resolved_at"] >= cutoff))
    ]
    t_unres = unres_tick.groupby("customer_id").size().reset_index(name="unresolved_tickets_at_cutoff")

    # Customer Feedback
    h_fb_6m = customer_feedback[(customer_feedback["submitted_at"] < cutoff) & (customer_feedback["submitted_at"] >= c6m)]
    fb_agg = h_fb_6m.groupby("customer_id")["rating_1_to_5"].mean().reset_index(name="avg_feedback_rating_prev_6m")
    fb_agg["has_feedback_rating"] = 1

    # App Sessions
    h_sess = app_sessions[(app_sessions["started_at"] < cutoff) & (app_sessions["started_at"] >= c1m)]
    s_agg = h_sess.groupby("customer_id").agg(
        sessions_prev_1m=("session_id", "count"),
        cart_events_prev_1m=("add_to_cart_events", "sum")
    ).reset_index()

    # Outreach
    h_out = service_outreach[(service_outreach["contacted_at"] < cutoff) & (service_outreach["contacted_at"] >= c3m)]
    o_agg = h_out.groupby("customer_id").size().reset_index(name="outreach_prev_3m")

    # Merges
    m_base = m_base.merge(p_6m, on="customer_id", how="left")
    m_base = m_base.merge(last_ord[["customer_id", "days_since_last_order", "has_prior_purchase"]], on="customer_id", how="left")
    m_base = m_base.merge(f_3m, on="customer_id", how="left")
    m_base = m_base.merge(f_all[["customer_id", "hist_late_delivery_rate"]], on="customer_id", how="left")
    m_base = m_base.merge(t_3m, on="customer_id", how="left")
    m_base = m_base.merge(t_unres, on="customer_id", how="left")
    m_base = m_base.merge(fb_agg, on="customer_id", how="left")
    m_base = m_base.merge(s_agg, on="customer_id", how="left")
    m_base = m_base.merge(o_agg, on="customer_id", how="left")

    all_records.append(m_base)

df_modeling = pd.concat(all_records, ignore_index=True)

# Impute and clean zero/unobserved representations
df_modeling["orders_prev_6m"] = df_modeling["orders_prev_6m"].fillna(0).astype(int)
df_modeling["spend_prev_6m"] = df_modeling["spend_prev_6m"].fillna(0.0)
df_modeling["avg_basket_value_prev_6m"] = df_modeling["avg_basket_value_prev_6m"].fillna(0.0)
df_modeling["has_prior_purchase"] = df_modeling["has_prior_purchase"].fillna(0).astype(int)
df_modeling["days_since_last_order"] = df_modeling["days_since_last_order"].fillna(365.0)
df_modeling["late_deliveries_prev_3m"] = df_modeling["late_deliveries_prev_3m"].fillna(0).astype(int)
df_modeling["avg_days_late_prev_3m"] = df_modeling["avg_days_late_prev_3m"].fillna(0.0)
df_modeling["hist_late_delivery_rate"] = df_modeling["hist_late_delivery_rate"].fillna(0.0)
df_modeling["tickets_prev_3m"] = df_modeling["tickets_prev_3m"].fillna(0).astype(int)
df_modeling["unresolved_tickets_at_cutoff"] = df_modeling["unresolved_tickets_at_cutoff"].fillna(0).astype(int)
df_modeling["has_feedback_rating"] = df_modeling["has_feedback_rating"].fillna(0).astype(int)
df_modeling["avg_feedback_rating_prev_6m"] = df_modeling["avg_feedback_rating_prev_6m"].fillna(3.5)
df_modeling["sessions_prev_1m"] = df_modeling["sessions_prev_1m"].fillna(0).astype(int)
df_modeling["cart_events_prev_1m"] = df_modeling["cart_events_prev_1m"].fillna(0).astype(int)
df_modeling["outreach_prev_3m"] = df_modeling["outreach_prev_3m"].fillna(0).astype(int)

# Split: strictly chronological (Train: Jul 2024 - Sep 2025; Holdout: Oct 2025 - Dec 2025)
df_modeling["split"] = np.where(df_modeling["prediction_month"] >= "2025-10", "holdout", "train")

print(f"Modelling table constructed in {time.time() - t1:.2f}s. Shape: {df_modeling.shape}")
print(f"Target breakdown:\n{df_modeling['purchased'].value_counts(normalize=True).rename('Proportion')}")
print(f"Split breakdown:\n{df_modeling['split'].value_counts()}")

# Export customer_month_features.csv and parquet
csv_path = artifacts_dir / "customer_month_features.csv"
parquet_path = artifacts_dir / "customer_month_features.parquet"
df_modeling.to_csv(csv_path, index=False)
try:
    df_modeling.to_parquet(parquet_path, index=False)
    print(f"Exported prepared dataset to: {csv_path} and {parquet_path}")
except Exception as e:
    print(f"Exported prepared dataset to: {csv_path} (parquet optional: {e})")

# ==============================================================================
# 4. EXPORT FEATURE DICTIONARY
# ==============================================================================
print("\n[4/7] Generating Feature Dictionary...")

feature_dict_data = [
    {
        "feature_name": "orders_prev_6m",
        "family": "Purchase History",
        "data_type": "int",
        "lookback_window": "Prior 6 calendar months (cutoff - 6m to cutoff)",
        "cutoff_availability": "status_updated_at < cutoff & order_status == 'DELIVERED'",
        "zero_unobserved_representation": "0 (no qualifying delivered orders in window)",
        "expected_signal": "Positive (+): Higher past order frequency signals strong habitual repeat purchasing."
    },
    {
        "feature_name": "spend_prev_6m",
        "family": "Purchase History",
        "data_type": "float",
        "lookback_window": "Prior 6 calendar months",
        "cutoff_availability": "status_updated_at < cutoff & order_items.line_total_inr",
        "zero_unobserved_representation": "0.0 INR",
        "expected_signal": "Positive (+): Higher customer monetary spend correlates with brand loyalty."
    },
    {
        "feature_name": "avg_basket_value_prev_6m",
        "family": "Purchase History",
        "data_type": "float",
        "lookback_window": "Prior 6 calendar months",
        "cutoff_availability": "spend_prev_6m / orders_prev_6m",
        "zero_unobserved_representation": "0.0 INR",
        "expected_signal": "Positive (+): Larger basket sizes indicate planned household replenishments."
    },
    {
        "feature_name": "days_since_last_order",
        "family": "Purchase History",
        "data_type": "float",
        "lookback_window": "All historical orders prior to cutoff",
        "cutoff_availability": "status_updated_at < cutoff",
        "zero_unobserved_representation": "365.0 days (capped default for never-purchased customers)",
        "expected_signal": "Negative (-): Greater latency since last purchase reflects customer disengagement/lapse."
    },
    {
        "feature_name": "has_prior_purchase",
        "family": "Purchase History",
        "data_type": "int (binary)",
        "lookback_window": "All history prior to cutoff",
        "cutoff_availability": "placed_at < cutoff & status_updated_at < cutoff",
        "zero_unobserved_representation": "0 (registered customer with zero completed orders)",
        "expected_signal": "Positive (+): Differentiates activated buyers from inactive signups."
    },
    {
        "feature_name": "late_deliveries_prev_3m",
        "family": "Fulfilment Experience",
        "data_type": "int",
        "lookback_window": "Prior 3 calendar months",
        "cutoff_availability": "deliveries.delivered_at < cutoff & days_late > 0",
        "zero_unobserved_representation": "0 (no late deliveries)",
        "expected_signal": "Negative (-): Fulfilment delays inflict direct friction and drive churn."
    },
    {
        "feature_name": "avg_days_late_prev_3m",
        "family": "Fulfilment Experience",
        "data_type": "float",
        "lookback_window": "Prior 3 calendar months",
        "cutoff_availability": "delivered_at < cutoff & days_late",
        "zero_unobserved_representation": "0.0 days",
        "expected_signal": "Negative (-): Severity of logistics delay intensifies customer dissatisfaction."
    },
    {
        "feature_name": "hist_late_delivery_rate",
        "family": "Fulfilment Experience",
        "data_type": "float",
        "lookback_window": "Lifetime history up to cutoff",
        "cutoff_availability": "delivered_at < cutoff",
        "zero_unobserved_representation": "0.0 (no late deliveries or zero orders)",
        "expected_signal": "Negative (-): Chronic poor delivery reliability erodes repeat trust."
    },
    {
        "feature_name": "tickets_prev_3m",
        "family": "Support & Feedback",
        "data_type": "int",
        "lookback_window": "Prior 3 calendar months",
        "cutoff_availability": "support_tickets.opened_at < cutoff",
        "zero_unobserved_representation": "0 (no service tickets)",
        "expected_signal": "Negative (-): Product/service disputes signal severe friction."
    },
    {
        "feature_name": "unresolved_tickets_at_cutoff",
        "family": "Support & Feedback",
        "data_type": "int",
        "lookback_window": "Point-in-time snapshot as of 00:00 on 1st of month",
        "cutoff_availability": "opened_at < cutoff & (resolved_at is null OR resolved_at >= cutoff)",
        "zero_unobserved_representation": "0 (no open tickets)",
        "expected_signal": "Negative (-): Active friction prevents repeat ordering until resolved."
    },
    {
        "feature_name": "avg_feedback_rating_prev_6m",
        "family": "Support & Feedback",
        "data_type": "float",
        "lookback_window": "Prior 6 calendar months",
        "cutoff_availability": "customer_feedback.submitted_at < cutoff",
        "zero_unobserved_representation": "3.5 (neutral midpoint imputation)",
        "expected_signal": "Positive (+): Satisfied customers (4-5 stars) repurchase at higher rates."
    },
    {
        "feature_name": "has_feedback_rating",
        "family": "Support & Feedback",
        "data_type": "int (binary)",
        "lookback_window": "Prior 6 calendar months",
        "cutoff_availability": "submitted_at < cutoff",
        "zero_unobserved_representation": "0 (no feedback submitted)",
        "expected_signal": "Positive (+): Providing feedback reflects customer brand engagement."
    },
    {
        "feature_name": "sessions_prev_1m",
        "family": "Engagement & Outreach",
        "data_type": "int",
        "lookback_window": "Prior 1 calendar month (cutoff - 1m to cutoff)",
        "cutoff_availability": "app_sessions.started_at < cutoff (deduplicated)",
        "zero_unobserved_representation": "0 (no app/web visits in month)",
        "expected_signal": "Positive (+): High digital traffic directly precedes buying decisions."
    },
    {
        "feature_name": "cart_events_prev_1m",
        "family": "Engagement & Outreach",
        "data_type": "int",
        "lookback_window": "Prior 1 calendar month",
        "cutoff_availability": "app_sessions.started_at < cutoff",
        "zero_unobserved_representation": "0 (no cart additions)",
        "expected_signal": "Positive (+): High commercial purchase intent."
    },
    {
        "feature_name": "outreach_prev_3m",
        "family": "Engagement & Outreach",
        "data_type": "int",
        "lookback_window": "Prior 3 calendar months",
        "cutoff_availability": "service_outreach.contacted_at < cutoff",
        "zero_unobserved_representation": "0 (no outreach attempts)",
        "expected_signal": "Uncertain / Mixed: Prior outreach targeted high-risk customers."
    }
]

df_feat_dict = pd.DataFrame(feature_dict_data)
df_feat_dict.to_csv(artifacts_dir / "feature_dictionary.csv", index=False)

# Also markdown
with open(artifacts_dir / "feature_dictionary.md", "w", encoding="utf-8") as f:
    f.write("# MarketLane Feature Dictionary\n\n")
    f.write("| Feature Name | Family | Lookback | Cutoff Availability | Zero/Unobserved Representation | Expected Signal |\n")
    f.write("|---|---|---|---|---|---|\n")
    for row in feature_dict_data:
        f.write(f"| `{row['feature_name']}` | {row['family']} | {row['lookback_window']} | {row['cutoff_availability']} | {row['zero_unobserved_representation']} | {row['expected_signal']} |\n")

print(f"Exported feature dictionary to {artifacts_dir / 'feature_dictionary.csv'} and .md")

# ==============================================================================
# 5. BASELINE MODEL & EVALUATION
# ==============================================================================
print("\n[5/7] Building and evaluating Baseline Rule-Based Model...")

class RuleBasedBaselineModel:
    """
    Non-ML heuristic baseline model replicating MarketLane's existing service operations.
    Prioritizes at-risk customers with recent delivery failures or unresolved tickets,
    while predicting repeat purchase probability based on recent activity (RFM heuristic).
    """
    def __init__(self, monthly_slot_capacity=900):
        self.capacity = monthly_slot_capacity
        self.name = "Rule_Based_Heuristic_Baseline"

    def score_priority(self, df):
        """
        Operational priority score for service recovery (higher = higher priority for 900 slots).
        Heuristic: Late deliveries (weight 3) + Tickets (weight 2) + Days late (weight 1).
        """
        score = (
            df["late_deliveries_prev_3m"] * 3.0 +
            df["unresolved_tickets_at_cutoff"] * 4.0 +
            df["tickets_prev_3m"] * 2.0 +
            df["avg_days_late_prev_3m"] * 0.5
        )
        return score

    def predict_proba(self, df):
        """
        Heuristic probability of repeat purchase:
        Based on active recency (days_since_last_order < 60) and past orders, penalized by delays.
        Normalized to [0, 1].
        """
        base = np.where(df["orders_prev_6m"] > 0, 0.40, 0.15)
        recency_bonus = np.where(df["days_since_last_order"] <= 45, 0.20, np.where(df["days_since_last_order"] <= 90, 0.10, 0.0))
        engagement_bonus = np.where(df["sessions_prev_1m"] >= 2, 0.15, 0.0)
        delay_penalty = np.where(df["late_deliveries_prev_3m"] >= 1, -0.15, 0.0)
        ticket_penalty = np.where(df["tickets_prev_3m"] >= 1, -0.10, 0.0)

        p = base + recency_bonus + engagement_bonus + delay_penalty + ticket_penalty
        return np.clip(p, 0.01, 0.95)

    def predict(self, df, threshold=0.40):
        return (self.predict_proba(df) >= threshold).astype(int)

baseline = RuleBasedBaselineModel(monthly_slot_capacity=900)

# Evaluate Baseline on Holdout (Oct - Dec 2025, 15,600 rows)
holdout_df = df_modeling[df_modeling["split"] == "holdout"].copy()
y_holdout = holdout_df["purchased"].values
p_base_holdout = baseline.predict_proba(holdout_df)
y_pred_base = baseline.predict(holdout_df, threshold=0.40)

baseline_auc = float(roc_auc_score(y_holdout, p_base_holdout))
baseline_pr_auc = float(average_precision_score(y_holdout, p_base_holdout))
baseline_brier = float(brier_score_loss(y_holdout, p_base_holdout))
baseline_acc = float(accuracy_score(y_holdout, y_pred_base))
baseline_prec = float(precision_score(y_holdout, y_pred_base, zero_division=0))
baseline_rec = float(recall_score(y_holdout, y_pred_base, zero_division=0))
baseline_f1 = float(f1_score(y_holdout, y_pred_base, zero_division=0))
cm_base = confusion_matrix(y_holdout, y_pred_base).tolist()

# Top 900 capacity outreach analysis per holdout month
holdout_months = holdout_df["prediction_month"].unique()
monthly_base_capture = []
for hm in holdout_months:
    m_sub = holdout_df[holdout_df["prediction_month"] == hm].copy()
    m_sub["priority_score"] = baseline.score_priority(m_sub)
    top_900 = m_sub.nlargest(900, "priority_score")
    actual_purchasers = top_900["purchased"].sum()
    monthly_base_capture.append({
        "month": hm,
        "slots": 900,
        "actual_purchasers_captured": int(actual_purchasers),
        "capture_rate": float(actual_purchasers / top_900["purchased"].count())
    })

baseline_metrics = {
    "model_name": "Baseline_Rule_Model",
    "description": "Operational rule heuristic combining recency/frequency rules and service failure thresholds.",
    "holdout_samples": len(holdout_df),
    "roc_auc": round(baseline_auc, 4),
    "pr_auc": round(baseline_pr_auc, 4),
    "brier_score": round(baseline_brier, 4),
    "accuracy": round(baseline_acc, 4),
    "precision": round(baseline_prec, 4),
    "recall": round(baseline_rec, 4),
    "f1_score": round(baseline_f1, 4),
    "confusion_matrix": cm_base,
    "top_900_slot_monthly_performance": monthly_base_capture
}

with open(artifacts_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
    json.dump(baseline_metrics, f, indent=2)

with open(artifacts_dir / "baseline_model.pkl", "wb") as f:
    pickle.dump(baseline, f)

print(f"Baseline Holdout ROC-AUC: {baseline_auc:.4f}, PR-AUC: {baseline_pr_auc:.4f}, Accuracy: {baseline_acc:.4f}")

# ==============================================================================
# 6. TRAIN & EVALUATE MODEL 1 (STATSMODELS LOGIT MLE)
# ==============================================================================
print("\n[6/7] Training Model 1: statsmodels.Logit MLE (Newton-Raphson)...")

candidate_features = [
    "orders_prev_6m",
    "spend_prev_6m",
    "avg_basket_value_prev_6m",
    "days_since_last_order",
    "has_prior_purchase",
    "late_deliveries_prev_3m",
    "avg_days_late_prev_3m",
    "hist_late_delivery_rate",
    "tickets_prev_3m",
    "unresolved_tickets_at_cutoff",
    "avg_feedback_rating_prev_6m",
    "sessions_prev_1m",
    "cart_events_prev_1m",
    "outreach_prev_3m"
]

train_df = df_modeling[df_modeling["split"] == "train"].copy()
y_train = train_df["purchased"].values

# Fit-time preprocessing on training data only
scaler_m1 = StandardScaler()
X_train_scaled = scaler_m1.fit_transform(train_df[candidate_features])
X_train_sm = sm.add_constant(pd.DataFrame(X_train_scaled, columns=candidate_features, index=train_df.index))

# Newton-Raphson MLE Logistic Regression
model_1 = sm.Logit(y_train, X_train_sm).fit(method="newton", maxiter=100, disp=False)
model_1_summary_str = model_1.summary().as_text()

with open(artifacts_dir / "model_1_summary.txt", "w", encoding="utf-8") as f:
    f.write(model_1_summary_str)

# Holdout evaluation
X_holdout_scaled = scaler_m1.transform(holdout_df[candidate_features])
X_holdout_sm = sm.add_constant(pd.DataFrame(X_holdout_scaled, columns=candidate_features, index=holdout_df.index))

p_m1_holdout = model_1.predict(X_holdout_sm).values
y_pred_m1 = (p_m1_holdout >= 0.40).astype(int)

m1_auc = float(roc_auc_score(y_holdout, p_m1_holdout))
m1_pr_auc = float(average_precision_score(y_holdout, p_m1_holdout))
m1_brier = float(brier_score_loss(y_holdout, p_m1_holdout))
m1_acc = float(accuracy_score(y_holdout, y_pred_m1))
m1_prec = float(precision_score(y_holdout, y_pred_m1, zero_division=0))
m1_rec = float(recall_score(y_holdout, y_pred_m1, zero_division=0))
m1_f1 = float(f1_score(y_holdout, y_pred_m1, zero_division=0))
cm_m1 = confusion_matrix(y_holdout, y_pred_m1).tolist()

# Decile gains table
holdout_eval_df = holdout_df[["customer_id", "prediction_month", "purchased"]].copy()
holdout_eval_df["score"] = p_m1_holdout
holdout_eval_df["decile"] = pd.qcut(holdout_eval_df["score"], q=10, labels=False, duplicates="drop")
holdout_eval_df["decile"] = 10 - holdout_eval_df["decile"] # 1 is highest score decile

decile_table = holdout_eval_df.groupby("decile").agg(
    customer_months=("purchased", "count"),
    actual_purchasers=("purchased", "sum"),
    purchase_rate=("purchased", "mean"),
    min_score=("score", "min"),
    max_score=("score", "max")
).reset_index().to_dict(orient="records")

# Top 900 capacity performance
monthly_m1_capture = []
for hm in holdout_months:
    m_sub = holdout_eval_df[holdout_eval_df["prediction_month"] == hm].copy()
    top_900 = m_sub.nlargest(900, "score")
    actual_purchasers = top_900["purchased"].sum()
    monthly_m1_capture.append({
        "month": hm,
        "slots": 900,
        "actual_purchasers_captured": int(actual_purchasers),
        "capture_rate": float(actual_purchasers / top_900["purchased"].count())
    })

# Extract coefficients table
coef_table = []
for param, coef, stderr, z, pval in zip(
    model_1.params.index, model_1.params.values, model_1.bse.values, model_1.tvalues.values, model_1.pvalues.values
):
    coef_table.append({
        "feature": param,
        "coef": round(float(coef), 4),
        "std_err": round(float(stderr), 4),
        "z_stat": round(float(z), 4),
        "p_value": round(float(pval), 5),
        "odds_ratio": round(float(np.exp(coef)), 4)
    })

model_1_metrics = {
    "model_name": "Model_1_Logit_Full_MLE",
    "method": "Maximum Likelihood Estimation via statsmodels Logit (newton)",
    "train_samples": len(train_df),
    "holdout_samples": len(holdout_df),
    "log_likelihood": round(float(model_1.llf), 2),
    "llr_pvalue": float(model_1.llr_pvalue),
    "pseudo_r2": round(float(model_1.prsquared), 4),
    "roc_auc": round(m1_auc, 4),
    "pr_auc": round(m1_pr_auc, 4),
    "brier_score": round(m1_brier, 4),
    "accuracy": round(m1_acc, 4),
    "precision": round(m1_prec, 4),
    "recall": round(m1_rec, 4),
    "f1_score": round(m1_f1, 4),
    "confusion_matrix": cm_m1,
    "coefficients": coef_table,
    "decile_gains": decile_table,
    "top_900_slot_monthly_performance": monthly_m1_capture
}

with open(artifacts_dir / "model_1_metrics.json", "w", encoding="utf-8") as f:
    json.dump(model_1_metrics, f, indent=2)

with open(artifacts_dir / "model_1_logit.pkl", "wb") as f:
    pickle.dump({"model": model_1, "scaler": scaler_m1, "features": candidate_features}, f)

print(f"Model 1 Logit Holdout ROC-AUC: {m1_auc:.4f}, PR-AUC: {m1_pr_auc:.4f}, Pseudo R2: {model_1.prsquared:.4f}")

# ==============================================================================
# 7. MODEL 2 (PARSIMONIOUS LOGIT MLE) & MODEL COMPARISON
# ==============================================================================
print("\n[7/7] Training Model 2: Parsimonious Logit MLE (Statistically Significant Core Drivers)...")

pruned_features = [
    "orders_prev_6m",
    "days_since_last_order",
    "late_deliveries_prev_3m",
    "tickets_prev_3m",
    "sessions_prev_1m"
]

scaler_m2 = StandardScaler()
X_train_m2_scaled = scaler_m2.fit_transform(train_df[pruned_features])
X_train_m2_sm = sm.add_constant(pd.DataFrame(X_train_m2_scaled, columns=pruned_features, index=train_df.index))

model_2 = sm.Logit(y_train, X_train_m2_sm).fit(method="newton", maxiter=100, disp=False)
model_2_summary_str = model_2.summary().as_text()

with open(artifacts_dir / "model_2_summary.txt", "w", encoding="utf-8") as f:
    f.write(model_2_summary_str)

X_holdout_m2_scaled = scaler_m2.transform(holdout_df[pruned_features])
X_holdout_m2_sm = sm.add_constant(pd.DataFrame(X_holdout_m2_scaled, columns=pruned_features, index=holdout_df.index))

p_m2_holdout = model_2.predict(X_holdout_m2_sm).values
y_pred_m2 = (p_m2_holdout >= 0.40).astype(int)

m2_auc = float(roc_auc_score(y_holdout, p_m2_holdout))
m2_pr_auc = float(average_precision_score(y_holdout, p_m2_holdout))
m2_brier = float(brier_score_loss(y_holdout, p_m2_holdout))
m2_acc = float(accuracy_score(y_holdout, y_pred_m2))
m2_prec = float(precision_score(y_holdout, y_pred_m2, zero_division=0))
m2_rec = float(recall_score(y_holdout, y_pred_m2, zero_division=0))
m2_f1 = float(f1_score(y_holdout, y_pred_m2, zero_division=0))
cm_m2 = confusion_matrix(y_holdout, y_pred_m2).tolist()

coef_table_m2 = []
for param, coef, stderr, z, pval in zip(
    model_2.params.index, model_2.params.values, model_2.bse.values, model_2.tvalues.values, model_2.pvalues.values
):
    coef_table_m2.append({
        "feature": param,
        "coef": round(float(coef), 4),
        "std_err": round(float(stderr), 4),
        "z_stat": round(float(z), 4),
        "p_value": round(float(pval), 5),
        "odds_ratio": round(float(np.exp(coef)), 4)
    })

model_2_metrics = {
    "model_name": "Model_2_Logit_Parsimonious_MLE",
    "method": "Parsimonious MLE Logit with key features: orders_prev_6m, days_since_last_order, late_deliveries_prev_3m, tickets_prev_3m, sessions_prev_1m",
    "train_samples": len(train_df),
    "holdout_samples": len(holdout_df),
    "log_likelihood": round(float(model_2.llf), 2),
    "llr_pvalue": float(model_2.llr_pvalue),
    "pseudo_r2": round(float(model_2.prsquared), 4),
    "roc_auc": round(m2_auc, 4),
    "pr_auc": round(m2_pr_auc, 4),
    "brier_score": round(m2_brier, 4),
    "accuracy": round(m2_acc, 4),
    "precision": round(m2_prec, 4),
    "recall": round(m2_rec, 4),
    "f1_score": round(m2_f1, 4),
    "confusion_matrix": cm_m2,
    "coefficients": coef_table_m2
}

with open(artifacts_dir / "model_2_metrics.json", "w", encoding="utf-8") as f:
    json.dump(model_2_metrics, f, indent=2)

with open(artifacts_dir / "model_2_logit.pkl", "wb") as f:
    pickle.dump({"model": model_2, "scaler": scaler_m2, "features": pruned_features}, f)

print(f"Model 2 Logit Holdout ROC-AUC: {m2_auc:.4f}, PR-AUC: {m2_pr_auc:.4f}, Pseudo R2: {model_2.prsquared:.4f}")

# Model comparison table
comparison = [
    {
        "Model": "Rule-Based Baseline",
        "Holdout ROC-AUC": round(baseline_auc, 4),
        "Holdout PR-AUC": round(baseline_pr_auc, 4),
        "Brier Score": round(baseline_brier, 4),
        "Accuracy": round(baseline_acc, 4),
        "Precision": round(baseline_prec, 4),
        "Recall": round(baseline_rec, 4),
        "F1 Score": round(baseline_f1, 4),
        "Pseudo R-Squared": "N/A (Heuristic)"
    },
    {
        "Model": "Model 1: Full Logit (14 Features)",
        "Holdout ROC-AUC": round(m1_auc, 4),
        "Holdout PR-AUC": round(m1_pr_auc, 4),
        "Brier Score": round(m1_brier, 4),
        "Accuracy": round(m1_acc, 4),
        "Precision": round(m1_prec, 4),
        "Recall": round(m1_rec, 4),
        "F1 Score": round(m1_f1, 4),
        "Pseudo R-Squared": round(float(model_1.prsquared), 4)
    },
    {
        "Model": "Model 2: Parsimonious Logit (5 Core Features)",
        "Holdout ROC-AUC": round(m2_auc, 4),
        "Holdout PR-AUC": round(m2_pr_auc, 4),
        "Brier Score": round(m2_brier, 4),
        "Accuracy": round(m2_acc, 4),
        "Precision": round(m2_prec, 4),
        "Recall": round(m2_rec, 4),
        "F1 Score": round(m2_f1, 4),
        "Pseudo R-Squared": round(float(model_2.prsquared), 4)
    }
]

df_comp = pd.DataFrame(comparison)
df_comp.to_csv(artifacts_dir / "model_comparison.csv", index=False)
with open(artifacts_dir / "model_comparison.json", "w", encoding="utf-8") as f:
    json.dump(comparison, f, indent=2)

print("\n" + "=" * 70)
print("MODEL COMPARISON ON HOLDOUT (OCTOBER - DECEMBER 2025):")
print("=" * 70)
print(df_comp.to_string(index=False))
print(f"\nAll artifacts successfully generated and exported to '{artifacts_dir.resolve()}'!")
