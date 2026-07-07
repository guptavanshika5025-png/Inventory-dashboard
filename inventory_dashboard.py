"""
Inventory Management Dashboard
--------------------------------
A complete Streamlit + Plotly application covering:
  1. Stock Level Overview
  2. Low Stock Alerts
  3. Category Analysis
  4. Supplier Analysis
  5. Inventory Valuation

Run with:
    pip install streamlit plotly pandas numpy --break-system-packages
    streamlit run inventory_dashboard.py

You can optionally upload your own CSV with these columns:
    product_id, product_name, category, supplier, unit_cost, unit_price,
    stock_qty, reorder_level, warehouse, last_restocked (date)

If no file is uploaded, realistic sample data is generated automatically.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Inventory Management Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_COLOR = "#4C6EF5"
DANGER_COLOR = "#E03131"
WARNING_COLOR = "#F59F00"
SUCCESS_COLOR = "#2F9E44"

CUSTOM_CSS = """
<style>
    .main > div {padding-top: 1.2rem;}
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #ECECEC;
        border-radius: 12px;
        padding: 14px 16px 8px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] {font-weight: 600; color: #555;}
    .alert-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: white;
    }
    h1, h2, h3 {font-weight: 700;}
    .section-divider {margin-top: 0.4rem; margin-bottom: 1rem;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data generation / loading
# --------------------------------------------------------------------------
@st.cache_data
def generate_sample_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = {
        "Electronics": ["Wireless Mouse", "USB-C Hub", "Bluetooth Speaker", "Webcam HD",
                        "Mechanical Keyboard", "Power Bank", "Smart Plug", "Monitor Stand"],
        "Office Supplies": ["A4 Paper Ream", "Stapler", "Sticky Notes", "Ballpoint Pens (Box)",
                             "Binder Clips", "Whiteboard Marker", "Desk Organizer", "Notebook"],
        "Furniture": ["Office Chair", "Standing Desk", "Bookshelf", "Filing Cabinet",
                      "Conference Table", "Desk Lamp", "Cable Tray", "Footrest"],
        "Kitchen & Pantry": ["Coffee Pods (Box)", "Paper Cups", "Tea Bags (Box)", "Sugar Packets",
                             "Water Bottles", "Snack Bars (Box)", "Napkins Pack", "Cutlery Set"],
        "Cleaning Supplies": ["Hand Sanitizer", "Disinfectant Spray", "Trash Bags (Roll)",
                              "Paper Towels", "All-Purpose Cleaner", "Microfiber Cloths"],
        "IT Hardware": ["HDMI Cable", "Ethernet Cable", "SSD 1TB", "RAM 16GB", "Laptop Charger",
                        "External Hard Drive", "Router", "Network Switch"],
    }

    suppliers = [
        "Acme Distributors", "Global Supply Co.", "Northline Logistics", "Prime Vendors Inc.",
        "Blue Ridge Trading", "Summit Wholesale", "Metro Source Partners", "Vertex Procurement",
    ]

    warehouses = ["Central Warehouse", "North DC", "South DC", "East Hub"]

    rows = []
    pid = 1000
    for category, products in categories.items():
        for product in products:
            pid += 1
            unit_cost = round(rng.uniform(2, 250), 2)
            markup = rng.uniform(1.15, 1.9)
            unit_price = round(unit_cost * markup, 2)
            stock_qty = int(rng.integers(0, 400))
            reorder_level = int(rng.integers(20, 80))
            supplier = rng.choice(suppliers)
            warehouse = rng.choice(warehouses)
            days_ago = int(rng.integers(1, 120))
            last_restocked = datetime.now() - timedelta(days=days_ago)
            lead_time_days = int(rng.integers(3, 21))
            monthly_units_sold = int(rng.integers(5, 300))

            rows.append({
                "product_id": f"SKU-{pid}",
                "product_name": product,
                "category": category,
                "supplier": supplier,
                "warehouse": warehouse,
                "unit_cost": unit_cost,
                "unit_price": unit_price,
                "stock_qty": stock_qty,
                "reorder_level": reorder_level,
                "last_restocked": last_restocked.date(),
                "lead_time_days": lead_time_days,
                "monthly_units_sold": monthly_units_sold,
            })

    df = pd.DataFrame(rows)
    return df


def load_uploaded_data(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    if "last_restocked" in df.columns:
        df["last_restocked"] = pd.to_datetime(df["last_restocked"], errors="coerce").dt.date
    required_defaults = {
        "lead_time_days": 7,
        "monthly_units_sold": 50,
        "warehouse": "Main Warehouse",
    }
    for col, default in required_defaults.items():
        if col not in df.columns:
            df[col] = default
    return df


def enrich_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["inventory_value_cost"] = df["stock_qty"] * df["unit_cost"]
    df["inventory_value_retail"] = df["stock_qty"] * df["unit_price"]
    df["potential_margin"] = df["inventory_value_retail"] - df["inventory_value_cost"]

    def status(row):
        if row["stock_qty"] == 0:
            return "Out of Stock"
        elif row["stock_qty"] <= row["reorder_level"]:
            return "Low Stock"
        elif row["stock_qty"] <= row["reorder_level"] * 2:
            return "Adequate"
        else:
            return "Overstocked"

    df["stock_status"] = df.apply(status, axis=1)

    # simple days-of-supply estimate
    df["daily_sales_rate"] = (df["monthly_units_sold"] / 30).replace(0, 0.1)
    df["days_of_supply"] = (df["stock_qty"] / df["daily_sales_rate"]).round(1)

    return df


# --------------------------------------------------------------------------
# Sidebar — data source & filters
# --------------------------------------------------------------------------
st.sidebar.title("📦 Inventory Controls")

data_source = st.sidebar.radio("Data source", ["Use sample data", "Upload CSV"], index=0)

if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload inventory CSV", type=["csv"])
    if uploaded_file is not None:
        raw_df = load_uploaded_data(uploaded_file)
    else:
        st.sidebar.info("No file uploaded yet — showing sample data instead.")
        raw_df = generate_sample_data()
else:
    raw_df = generate_sample_data()

data = enrich_data(raw_df)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

all_categories = sorted(data["category"].unique().tolist())
selected_categories = st.sidebar.multiselect("Category", all_categories, default=all_categories)

all_suppliers = sorted(data["supplier"].unique().tolist())
selected_suppliers = st.sidebar.multiselect("Supplier", all_suppliers, default=all_suppliers)

all_warehouses = sorted(data["warehouse"].unique().tolist())
selected_warehouses = st.sidebar.multiselect("Warehouse", all_warehouses, default=all_warehouses)

status_options = ["Out of Stock", "Low Stock", "Adequate", "Overstocked"]
selected_statuses = st.sidebar.multiselect("Stock Status", status_options, default=status_options)

search_term = st.sidebar.text_input("Search product name / SKU")

st.sidebar.markdown("---")
low_stock_multiplier = st.sidebar.slider(
    "Low-stock alert sensitivity (x reorder level)", 1.0, 2.0, 1.0, 0.1,
    help="Flag items as low stock when quantity <= reorder level * this multiplier"
)

# Apply filters
filtered = data[
    data["category"].isin(selected_categories)
    & data["supplier"].isin(selected_suppliers)
    & data["warehouse"].isin(selected_warehouses)
    & data["stock_status"].isin(selected_statuses)
].copy()

if search_term:
    mask = (
        filtered["product_name"].str.contains(search_term, case=False, na=False)
        | filtered["product_id"].str.contains(search_term, case=False, na=False)
    )
    filtered = filtered[mask]

# recompute low-stock flag based on sensitivity slider
filtered["is_low_stock"] = filtered["stock_qty"] <= (filtered["reorder_level"] * low_stock_multiplier)

# --------------------------------------------------------------------------
# Header + KPIs
# --------------------------------------------------------------------------
st.title("📦 Inventory Management Dashboard")
st.caption(f"Last updated: {datetime.now().strftime('%B %d, %Y — %H:%M')}  •  "
           f"{len(filtered):,} of {len(data):,} SKUs shown")

kpi_cols = st.columns(5)

total_skus = len(filtered)
total_units = int(filtered["stock_qty"].sum())
total_value_cost = filtered["inventory_value_cost"].sum()
total_value_retail = filtered["inventory_value_retail"].sum()
low_stock_count = int(filtered["is_low_stock"].sum())
out_of_stock_count = int((filtered["stock_qty"] == 0).sum())

with kpi_cols[0]:
    st.metric("Total SKUs", f"{total_skus:,}")
with kpi_cols[1]:
    st.metric("Units in Stock", f"{total_units:,}")
with kpi_cols[2]:
    st.metric("Inventory Value (Cost)", f"${total_value_cost:,.0f}")
with kpi_cols[3]:
    st.metric("Inventory Value (Retail)", f"${total_value_retail:,.0f}")
with kpi_cols[4]:
    st.metric("Low / Out of Stock", f"{low_stock_count:,}", delta=f"{out_of_stock_count} out of stock",
               delta_color="inverse")

st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

tabs = st.tabs([
    "📊 Stock Levels",
    "🚨 Low Stock Alerts",
    "🗂️ Category Analysis",
    "🏭 Supplier Analysis",
    "💰 Inventory Valuation",
])

# --------------------------------------------------------------------------
# TAB 1 — Stock Levels
# --------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Stock Level Overview")

    col1, col2 = st.columns([2, 1])

    with col1:
        top_n = st.slider("Show top N products by stock quantity", 5, 50, 20, key="stock_topn")
        stock_sorted = filtered.sort_values("stock_qty", ascending=False).head(top_n)

        fig_stock = px.bar(
            stock_sorted,
            x="stock_qty",
            y="product_name",
            orientation="h",
            color="stock_status",
            color_discrete_map={
                "Out of Stock": DANGER_COLOR,
                "Low Stock": WARNING_COLOR,
                "Adequate": PRIMARY_COLOR,
                "Overstocked": SUCCESS_COLOR,
            },
            hover_data=["category", "supplier", "reorder_level"],
            title=f"Top {top_n} Products by Stock Quantity",
        )
        fig_stock.update_layout(yaxis={"categoryorder": "total ascending"}, height=600,
                                 legend_title_text="Status")
        st.plotly_chart(fig_stock, use_container_width=True)

    with col2:
        status_counts = filtered["stock_status"].value_counts().reindex(status_options).fillna(0)
        fig_donut = go.Figure(data=[go.Pie(
            labels=status_counts.index,
            values=status_counts.values,
            hole=0.55,
            marker_colors=[DANGER_COLOR, WARNING_COLOR, PRIMARY_COLOR, SUCCESS_COLOR],
        )])
        fig_donut.update_layout(title="Stock Status Breakdown", height=340, showlegend=True)
        st.plotly_chart(fig_donut, use_container_width=True)

        fig_dos = px.histogram(
            filtered, x="days_of_supply", nbins=30,
            title="Days of Supply Distribution",
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig_dos.update_layout(height=280, xaxis_title="Days of Supply", yaxis_title="# SKUs")
        st.plotly_chart(fig_dos, use_container_width=True)

    st.markdown("#### Warehouse Comparison")
    wh_summary = filtered.groupby("warehouse").agg(
        total_units=("stock_qty", "sum"),
        skus=("product_id", "count"),
        value_cost=("inventory_value_cost", "sum"),
    ).reset_index()
    fig_wh = px.bar(
        wh_summary, x="warehouse", y="total_units", color="warehouse",
        text="skus", title="Units in Stock by Warehouse",
    )
    fig_wh.update_traces(texttemplate="%{text} SKUs", textposition="outside")
    fig_wh.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_wh, use_container_width=True)

    with st.expander("View full stock table"):
        st.dataframe(
            filtered[["product_id", "product_name", "category", "supplier", "warehouse",
                      "stock_qty", "reorder_level", "stock_status", "days_of_supply"]]
            .sort_values("stock_qty"),
            use_container_width=True, hide_index=True,
        )

# --------------------------------------------------------------------------
# TAB 2 — Low Stock Alerts
# --------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Low Stock & Reorder Alerts")

    alert_df = filtered[filtered["is_low_stock"]].sort_values("stock_qty")

    a1, a2, a3 = st.columns(3)
    a1.metric("Items Needing Reorder", f"{len(alert_df):,}")
    a2.metric("Out of Stock Items", f"{int((alert_df['stock_qty'] == 0).sum()):,}")
    est_reorder_cost = ((alert_df["reorder_level"] * 2 - alert_df["stock_qty"]).clip(lower=0)
                         * alert_df["unit_cost"]).sum()
    a3.metric("Est. Cost to Restock", f"${est_reorder_cost:,.0f}")

    if alert_df.empty:
        st.success("No low-stock or out-of-stock items match the current filters. ✅")
    else:
        st.warning(f"{len(alert_df)} product(s) are at or below the reorder threshold "
                   f"({low_stock_multiplier:.1f}× reorder level).")

        fig_alert = px.bar(
            alert_df.head(30),
            x="product_name", y="stock_qty",
            color="days_of_supply",
            color_continuous_scale="RdYlGn",
            hover_data=["supplier", "reorder_level", "lead_time_days"],
            title="Lowest Stock Items (top 30) — colored by Days of Supply",
        )
        fig_alert.update_layout(xaxis_tickangle=-40, height=480)
        st.plotly_chart(fig_alert, use_container_width=True)

        st.markdown("#### Reorder Recommendation Table")
        alert_display = alert_df.copy()
        alert_display["suggested_reorder_qty"] = (
            alert_display["reorder_level"] * 2 - alert_display["stock_qty"]
        ).clip(lower=0).astype(int)
        alert_display["estimated_cost"] = (
            alert_display["suggested_reorder_qty"] * alert_display["unit_cost"]
        ).round(2)

        def badge(status):
            color = {"Out of Stock": DANGER_COLOR, "Low Stock": WARNING_COLOR}.get(status, "#999")
            return f"<span class='alert-badge' style='background:{color}'>{status}</span>"

        alert_display["Status"] = alert_display["stock_status"].apply(badge)

        show_cols = ["product_id", "product_name", "category", "supplier", "stock_qty",
                     "reorder_level", "lead_time_days", "suggested_reorder_qty",
                     "estimated_cost", "Status"]
        st.write(
            alert_display[show_cols].rename(columns={
                "product_id": "SKU", "product_name": "Product", "category": "Category",
                "supplier": "Supplier", "stock_qty": "In Stock", "reorder_level": "Reorder Lvl",
                "lead_time_days": "Lead Time (d)", "suggested_reorder_qty": "Suggested Qty",
                "estimated_cost": "Est. Cost ($)",
            }).to_html(escape=False, index=False),
            unsafe_allow_html=True,
        )

        csv_data = alert_display[show_cols[:-1]].to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download reorder list (CSV)", csv_data,
                            file_name="reorder_list.csv", mime="text/csv")

# --------------------------------------------------------------------------
# TAB 3 — Category Analysis
# --------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Category Analysis")

    cat_summary = filtered.groupby("category").agg(
        skus=("product_id", "count"),
        total_units=("stock_qty", "sum"),
        value_cost=("inventory_value_cost", "sum"),
        value_retail=("inventory_value_retail", "sum"),
        avg_unit_cost=("unit_cost", "mean"),
        low_stock_items=("is_low_stock", "sum"),
    ).reset_index().sort_values("value_cost", ascending=False)

    c1, c2 = st.columns(2)
    with c1:
        fig_cat_value = px.bar(
            cat_summary, x="category", y="value_cost", color="category",
            title="Inventory Value (Cost) by Category", text_auto=".2s",
        )
        fig_cat_value.update_layout(showlegend=False, height=420, xaxis_tickangle=-25)
        st.plotly_chart(fig_cat_value, use_container_width=True)

    with c2:
        fig_cat_units = px.pie(
            cat_summary, names="category", values="total_units",
            title="Share of Units by Category", hole=0.4,
        )
        fig_cat_units.update_layout(height=420)
        st.plotly_chart(fig_cat_units, use_container_width=True)

    fig_cat_scatter = px.scatter(
        filtered, x="unit_cost", y="monthly_units_sold", color="category",
        size="stock_qty", hover_name="product_name",
        title="Unit Cost vs. Monthly Units Sold (bubble size = stock qty)",
    )
    fig_cat_scatter.update_layout(height=460)
    st.plotly_chart(fig_cat_scatter, use_container_width=True)

    st.markdown("#### Category Summary Table")
    st.dataframe(
        cat_summary.rename(columns={
            "category": "Category", "skus": "# SKUs", "total_units": "Total Units",
            "value_cost": "Value (Cost)", "value_retail": "Value (Retail)",
            "avg_unit_cost": "Avg Unit Cost", "low_stock_items": "Low Stock Items",
        }).style.format({
            "Value (Cost)": "${:,.0f}", "Value (Retail)": "${:,.0f}", "Avg Unit Cost": "${:,.2f}",
        }),
        use_container_width=True, hide_index=True,
    )

# --------------------------------------------------------------------------
# TAB 4 — Supplier Analysis
# --------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Supplier Analysis")

    sup_summary = filtered.groupby("supplier").agg(
        skus=("product_id", "count"),
        total_units=("stock_qty", "sum"),
        value_cost=("inventory_value_cost", "sum"),
        avg_lead_time=("lead_time_days", "mean"),
        low_stock_items=("is_low_stock", "sum"),
    ).reset_index().sort_values("value_cost", ascending=False)

    s1, s2 = st.columns(2)
    with s1:
        fig_sup_value = px.bar(
            sup_summary, x="value_cost", y="supplier", orientation="h",
            color="avg_lead_time", color_continuous_scale="Blues",
            title="Inventory Value by Supplier (colored by avg lead time)",
        )
        fig_sup_value.update_layout(yaxis={"categoryorder": "total ascending"}, height=440)
        st.plotly_chart(fig_sup_value, use_container_width=True)

    with s2:
        fig_sup_lead = px.scatter(
            sup_summary, x="avg_lead_time", y="low_stock_items", size="skus",
            color="supplier", hover_name="supplier",
            title="Lead Time vs. Low Stock Exposure by Supplier",
        )
        fig_sup_lead.update_layout(height=440, xaxis_title="Avg Lead Time (days)",
                                    yaxis_title="# Low Stock Items")
        st.plotly_chart(fig_sup_lead, use_container_width=True)

    fig_sup_cat = px.treemap(
        filtered, path=["supplier", "category"], values="inventory_value_cost",
        color="inventory_value_cost", color_continuous_scale="Viridis",
        title="Supplier → Category Inventory Value Breakdown",
    )
    fig_sup_cat.update_layout(height=500)
    st.plotly_chart(fig_sup_cat, use_container_width=True)

    st.markdown("#### Supplier Summary Table")
    st.dataframe(
        sup_summary.rename(columns={
            "supplier": "Supplier", "skus": "# SKUs", "total_units": "Total Units",
            "value_cost": "Value (Cost)", "avg_lead_time": "Avg Lead Time (d)",
            "low_stock_items": "Low Stock Items",
        }).style.format({"Value (Cost)": "${:,.0f}", "Avg Lead Time (d)": "{:.1f}"}),
        use_container_width=True, hide_index=True,
    )

# --------------------------------------------------------------------------
# TAB 5 — Inventory Valuation
# --------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Inventory Valuation")

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Total Value (Cost)", f"${total_value_cost:,.0f}")
    v2.metric("Total Value (Retail)", f"${total_value_retail:,.0f}")
    potential_margin = filtered["potential_margin"].sum()
    v3.metric("Potential Margin", f"${potential_margin:,.0f}")
    margin_pct = (potential_margin / total_value_retail * 100) if total_value_retail else 0
    v4.metric("Margin %", f"{margin_pct:,.1f}%")

    val_method = st.radio(
        "Valuation basis", ["Cost", "Retail"], horizontal=True, key="valuation_basis"
    )
    value_col = "inventory_value_cost" if val_method == "Cost" else "inventory_value_retail"

    top_value_products = filtered.sort_values(value_col, ascending=False).head(15)
    fig_val_top = px.bar(
        top_value_products, x=value_col, y="product_name", orientation="h",
        color="category", title=f"Top 15 Products by Inventory Value ({val_method})",
    )
    fig_val_top.update_layout(yaxis={"categoryorder": "total ascending"}, height=520)
    st.plotly_chart(fig_val_top, use_container_width=True)

    vc1, vc2 = st.columns(2)
    with vc1:
        val_by_status = filtered.groupby("stock_status")[value_col].sum().reindex(status_options).fillna(0)
        fig_val_status = px.bar(
            x=val_by_status.index, y=val_by_status.values,
            color=val_by_status.index,
            color_discrete_map={
                "Out of Stock": DANGER_COLOR, "Low Stock": WARNING_COLOR,
                "Adequate": PRIMARY_COLOR, "Overstocked": SUCCESS_COLOR,
            },
            title=f"Inventory Value by Stock Status ({val_method})",
            labels={"x": "Stock Status", "y": "Value ($)"},
        )
        fig_val_status.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_val_status, use_container_width=True)

    with vc2:
        filtered_sorted = filtered.sort_values(value_col, ascending=False).reset_index(drop=True)
        filtered_sorted["cum_pct"] = filtered_sorted[value_col].cumsum() / filtered_sorted[value_col].sum() * 100
        filtered_sorted["sku_pct"] = (filtered_sorted.index + 1) / len(filtered_sorted) * 100

        fig_pareto = go.Figure()
        fig_pareto.add_trace(go.Scatter(
            x=filtered_sorted["sku_pct"], y=filtered_sorted["cum_pct"],
            mode="lines", line=dict(color=PRIMARY_COLOR, width=3),
            name="Cumulative Value %",
        ))
        fig_pareto.add_hline(y=80, line_dash="dash", line_color=DANGER_COLOR,
                              annotation_text="80% of value")
        fig_pareto.update_layout(
            title="Pareto Analysis: % of SKUs vs. % of Inventory Value",
            xaxis_title="% of SKUs (sorted by value)", yaxis_title="Cumulative Value %",
            height=380,
        )
        st.plotly_chart(fig_pareto, use_container_width=True)

    with st.expander("View full valuation table"):
        st.dataframe(
            filtered[["product_id", "product_name", "category", "supplier", "stock_qty",
                      "unit_cost", "unit_price", "inventory_value_cost",
                      "inventory_value_retail", "potential_margin"]]
            .sort_values("inventory_value_cost", ascending=False)
            .style.format({
                "unit_cost": "${:,.2f}", "unit_price": "${:,.2f}",
                "inventory_value_cost": "${:,.0f}", "inventory_value_retail": "${:,.0f}",
                "potential_margin": "${:,.0f}",
            }),
            use_container_width=True, hide_index=True,
        )

    csv_full = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download filtered inventory (CSV)", csv_full,
                        file_name="inventory_filtered.csv", mime="text/csv")

st.markdown("---")
st.caption("Built with Streamlit + Plotly • Upload your own CSV in the sidebar to replace sample data.")
