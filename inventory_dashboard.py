"""
Inventory Management Dashboard
--------------------------------
A complete Streamlit + Plotly application for inventory management.

Features:
    - Stock level overview
    - Low stock alerts
    - Category analysis
    - Supplier analysis
    - Inventory valuation

Run with:
    streamlit run inventory_dashboard.py

If you have your own data, upload a CSV with these columns:
    sku, product_name, category, supplier, quantity, reorder_point,
    unit_cost, unit_price, last_restocked (YYYY-MM-DD)
Otherwise the app will generate realistic sample data automatically.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Inventory Management Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Sample data generation
# --------------------------------------------------------------------------
@st.cache_data
def generate_sample_data(n_items: int = 250, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = [
        "Electronics", "Office Supplies", "Furniture", "Apparel",
        "Food & Beverage", "Hardware", "Health & Beauty", "Toys",
    ]
    suppliers = [
        "Acme Distribution", "Global Supply Co.", "Northstar Traders",
        "Prime Wholesale", "Blue Ridge Logistics", "Summit Sourcing",
        "Pioneer Imports", "Vertex Vendors",
    ]

    product_prefixes = {
        "Electronics": ["USB Cable", "Wireless Mouse", "Bluetooth Speaker", "HDMI Adapter", "Power Bank", "Webcam"],
        "Office Supplies": ["Notebook", "Stapler", "Ballpoint Pen Pack", "Sticky Notes", "Binder Clips", "Desk Organizer"],
        "Furniture": ["Office Chair", "Standing Desk", "Bookshelf", "Filing Cabinet", "Monitor Stand", "Desk Lamp"],
        "Apparel": ["Cotton T-Shirt", "Fleece Hoodie", "Denim Jeans", "Wool Socks", "Baseball Cap", "Rain Jacket"],
        "Food & Beverage": ["Coffee Beans 1kg", "Herbal Tea Box", "Granola Bars", "Sparkling Water", "Trail Mix", "Protein Powder"],
        "Hardware": ["Cordless Drill", "Hex Key Set", "Duct Tape", "Extension Cord", "LED Bulb Pack", "Tool Box"],
        "Health & Beauty": ["Hand Sanitizer", "Face Moisturizer", "Vitamin C Tablets", "Shampoo Bottle", "Lip Balm", "First Aid Kit"],
        "Toys": ["Building Blocks Set", "Puzzle 500pc", "RC Car", "Plush Bear", "Board Game", "Yo-Yo"],
    }

    rows = []
    for i in range(n_items):
        category = rng.choice(categories)
        supplier = rng.choice(suppliers)
        base_name = rng.choice(product_prefixes[category])
        sku = f"{category[:3].upper()}-{1000 + i}"
        product_name = f"{base_name} #{i + 1}"

        unit_cost = round(float(rng.uniform(2, 250)), 2)
        markup = rng.uniform(1.25, 2.2)
        unit_price = round(unit_cost * markup, 2)

        reorder_point = int(rng.integers(10, 60))
        # Skew quantities so a meaningful chunk fall below reorder point
        quantity = int(max(0, rng.normal(reorder_point * 1.6, reorder_point * 0.9)))

        days_ago = int(rng.integers(1, 180))
        last_restocked = (datetime.today() - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        rows.append({
            "sku": sku,
            "product_name": product_name,
            "category": category,
            "supplier": supplier,
            "quantity": quantity,
            "reorder_point": reorder_point,
            "unit_cost": unit_cost,
            "unit_price": unit_price,
            "last_restocked": last_restocked,
        })

    return pd.DataFrame(rows)


def load_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = generate_sample_data()

    required_cols = {
        "sku", "product_name", "category", "supplier", "quantity",
        "reorder_point", "unit_cost", "unit_price", "last_restocked",
    }
    missing = required_cols - set(df.columns)
    if missing:
        st.error(f"Uploaded file is missing required columns: {', '.join(sorted(missing))}")
        st.stop()

    df["last_restocked"] = pd.to_datetime(df["last_restocked"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)
    df["reorder_point"] = pd.to_numeric(df["reorder_point"], errors="coerce").fillna(0)
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce").fillna(0)
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0)

    df["inventory_value_cost"] = df["quantity"] * df["unit_cost"]
    df["inventory_value_retail"] = df["quantity"] * df["unit_price"]
    df["potential_margin"] = df["inventory_value_retail"] - df["inventory_value_cost"]

    def stock_status(row):
        if row["quantity"] <= 0:
            return "Out of Stock"
        elif row["quantity"] <= row["reorder_point"]:
            return "Low Stock"
        elif row["quantity"] <= row["reorder_point"] * 1.5:
            return "Adequate"
        else:
            return "Overstocked"

    df["stock_status"] = df.apply(stock_status, axis=1)
    return df


# --------------------------------------------------------------------------
# Sidebar - data source & filters
# --------------------------------------------------------------------------
st.sidebar.title("📦 Inventory Controls")

uploaded_file = st.sidebar.file_uploader("Upload inventory CSV (optional)", type=["csv"])
df_raw = load_data(uploaded_file)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

all_categories = sorted(df_raw["category"].unique())
all_suppliers = sorted(df_raw["supplier"].unique())

selected_categories = st.sidebar.multiselect("Category", all_categories, default=all_categories)
selected_suppliers = st.sidebar.multiselect("Supplier", all_suppliers, default=all_suppliers)

status_options = ["Out of Stock", "Low Stock", "Adequate", "Overstocked"]
selected_statuses = st.sidebar.multiselect("Stock Status", status_options, default=status_options)

search_term = st.sidebar.text_input("Search product name or SKU")

df = df_raw[
    df_raw["category"].isin(selected_categories)
    & df_raw["supplier"].isin(selected_suppliers)
    & df_raw["stock_status"].isin(selected_statuses)
]

if search_term:
    mask = (
        df["product_name"].str.contains(search_term, case=False, na=False)
        | df["sku"].str.contains(search_term, case=False, na=False)
    )
    df = df[mask]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(df)}** of **{len(df_raw)}** items")

# --------------------------------------------------------------------------
# Header & KPIs
# --------------------------------------------------------------------------
st.title("📦 Inventory Management Dashboard")
st.caption("Stock levels · Low stock alerts · Category & supplier analysis · Inventory valuation")

if df.empty:
    st.warning("No items match the current filters. Adjust filters in the sidebar.")
    st.stop()

total_skus = df["sku"].nunique()
total_units = int(df["quantity"].sum())
total_value_cost = df["inventory_value_cost"].sum()
total_value_retail = df["inventory_value_retail"].sum()
low_stock_count = (df["stock_status"] == "Low Stock").sum()
out_of_stock_count = (df["stock_status"] == "Out of Stock").sum()

kpi_cols = st.columns(6)
kpi_cols[0].metric("Total SKUs", f"{total_skus:,}")
kpi_cols[1].metric("Total Units", f"{total_units:,}")
kpi_cols[2].metric("Inventory Value (Cost)", f"${total_value_cost:,.0f}")
kpi_cols[3].metric("Inventory Value (Retail)", f"${total_value_retail:,.0f}")
kpi_cols[4].metric("Low Stock Items", f"{low_stock_count:,}", delta=None,
                    delta_color="inverse")
kpi_cols[5].metric("Out of Stock Items", f"{out_of_stock_count:,}", delta=None,
                    delta_color="inverse")

st.markdown("---")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_stock, tab_alerts, tab_category, tab_supplier, tab_valuation = st.tabs([
    "📊 Stock Levels",
    "🚨 Low Stock Alerts",
    "🗂️ Category Analysis",
    "🏭 Supplier Analysis",
    "💰 Inventory Valuation",
])

# --------------------------------------------------------------------------
# TAB 1: Stock Levels
# --------------------------------------------------------------------------
with tab_stock:
    st.subheader("Stock Level Overview")

    col1, col2 = st.columns([1, 1])

    with col1:
        status_counts = df["stock_status"].value_counts().reindex(status_options).fillna(0)
        color_map = {
            "Out of Stock": "#d62728",
            "Low Stock": "#ff7f0e",
            "Adequate": "#2ca02c",
            "Overstocked": "#1f77b4",
        }
        fig_status = go.Figure(
            data=[go.Pie(
                labels=status_counts.index,
                values=status_counts.values,
                hole=0.45,
                marker=dict(colors=[color_map[s] for s in status_counts.index]),
            )]
        )
        fig_status.update_layout(title="Items by Stock Status", height=380)
        st.plotly_chart(fig_status, use_container_width=True)

    with col2:
        top_n = st.slider("Show top N items by quantity", 5, 50, 15, key="stock_top_n")
        top_items = df.nlargest(top_n, "quantity").sort_values("quantity")
        fig_top = px.bar(
            top_items,
            x="quantity",
            y="product_name",
            orientation="h",
            color="stock_status",
            color_discrete_map=color_map,
            title=f"Top {top_n} Items by Quantity on Hand",
        )
        fig_top.update_layout(height=380, yaxis_title="", xaxis_title="Quantity")
        st.plotly_chart(fig_top, use_container_width=True)

    st.markdown("#### Quantity vs. Reorder Point")
    scatter_sample = df.sample(min(len(df), 300), random_state=1)
    fig_scatter = px.scatter(
        scatter_sample,
        x="reorder_point",
        y="quantity",
        color="stock_status",
        color_discrete_map=color_map,
        hover_data=["sku", "product_name", "category", "supplier"],
        title="Quantity on Hand vs. Reorder Point (per item)",
    )
    max_val = max(df["reorder_point"].max(), df["quantity"].max()) * 1.05
    fig_scatter.add_shape(
        type="line", x0=0, y0=0, x1=max_val, y1=max_val,
        line=dict(color="gray", dash="dash"),
    )
    fig_scatter.update_layout(height=450)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("#### Full Inventory Table")
    st.dataframe(
        df[[
            "sku", "product_name", "category", "supplier", "quantity",
            "reorder_point", "stock_status", "unit_cost", "unit_price", "last_restocked",
        ]].sort_values("quantity"),
        use_container_width=True,
        height=350,
    )

# --------------------------------------------------------------------------
# TAB 2: Low Stock Alerts
# --------------------------------------------------------------------------
with tab_alerts:
    st.subheader("Low Stock & Out-of-Stock Alerts")

    alert_df = df[df["stock_status"].isin(["Out of Stock", "Low Stock"])].copy()
    alert_df["units_needed"] = (alert_df["reorder_point"] * 1.5 - alert_df["quantity"]).clip(lower=0).round().astype(int)
    alert_df["reorder_cost"] = alert_df["units_needed"] * alert_df["unit_cost"]

    a1, a2, a3 = st.columns(3)
    a1.metric("Items Needing Reorder", f"{len(alert_df):,}")
    a2.metric("Total Units to Reorder", f"{int(alert_df['units_needed'].sum()):,}")
    a3.metric("Estimated Reorder Cost", f"${alert_df['reorder_cost'].sum():,.0f}")

    if alert_df.empty:
        st.success("No items are currently low on stock or out of stock. ✅")
    else:
        st.markdown("#### Items Requiring Attention")
        severity_order = {"Out of Stock": 0, "Low Stock": 1}
        alert_df["_sort"] = alert_df["stock_status"].map(severity_order)
        alert_display = alert_df.sort_values(["_sort", "quantity"]).drop(columns="_sort")

        def highlight_status(row):
            color = "#ffe5e5" if row["stock_status"] == "Out of Stock" else "#fff3cd"
            return [f"background-color: {color}"] * len(row)

        st.dataframe(
            alert_display[[
                "sku", "product_name", "category", "supplier", "quantity",
                "reorder_point", "stock_status", "units_needed", "reorder_cost",
            ]].style.apply(highlight_status, axis=1),
            use_container_width=True,
            height=350,
        )

        st.markdown("#### Reorder Cost by Supplier")
        supplier_reorder = alert_df.groupby("supplier", as_index=False)["reorder_cost"].sum().sort_values(
            "reorder_cost", ascending=False
        )
        fig_reorder = px.bar(
            supplier_reorder,
            x="supplier",
            y="reorder_cost",
            title="Estimated Reorder Cost by Supplier",
            color="reorder_cost",
            color_continuous_scale="Oranges",
        )
        fig_reorder.update_layout(height=400, xaxis_title="", yaxis_title="Reorder Cost ($)")
        st.plotly_chart(fig_reorder, use_container_width=True)

        st.markdown("#### Low Stock Items by Category")
        cat_alert = alert_df.groupby(["category", "stock_status"], as_index=False).size()
        fig_cat_alert = px.bar(
            cat_alert,
            x="category",
            y="size",
            color="stock_status",
            color_discrete_map={"Out of Stock": "#d62728", "Low Stock": "#ff7f0e"},
            barmode="stack",
            title="Alert Count by Category",
        )
        fig_cat_alert.update_layout(height=400, xaxis_title="", yaxis_title="Number of Items")
        st.plotly_chart(fig_cat_alert, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 3: Category Analysis
# --------------------------------------------------------------------------
with tab_category:
    st.subheader("Category Analysis")

    cat_summary = df.groupby("category", as_index=False).agg(
        total_units=("quantity", "sum"),
        sku_count=("sku", "nunique"),
        value_cost=("inventory_value_cost", "sum"),
        value_retail=("inventory_value_retail", "sum"),
        avg_unit_cost=("unit_cost", "mean"),
    ).sort_values("value_retail", ascending=False)

    c1, c2 = st.columns(2)
    with c1:
        fig_cat_value = px.bar(
            cat_summary,
            x="category",
            y=["value_cost", "value_retail"],
            barmode="group",
            title="Inventory Value by Category (Cost vs Retail)",
        )
        fig_cat_value.update_layout(height=420, xaxis_title="", yaxis_title="Value ($)", legend_title="")
        st.plotly_chart(fig_cat_value, use_container_width=True)

    with c2:
        fig_cat_units = px.pie(
            cat_summary,
            names="category",
            values="total_units",
            title="Share of Units on Hand by Category",
            hole=0.4,
        )
        fig_cat_units.update_layout(height=420)
        st.plotly_chart(fig_cat_units, use_container_width=True)

    st.markdown("#### Stock Health by Category")
    cat_status = df.groupby(["category", "stock_status"], as_index=False).size()
    fig_cat_status = px.bar(
        cat_status,
        x="category",
        y="size",
        color="stock_status",
        color_discrete_map={
            "Out of Stock": "#d62728", "Low Stock": "#ff7f0e",
            "Adequate": "#2ca02c", "Overstocked": "#1f77b4",
        },
        barmode="stack",
        title="Stock Status Composition by Category",
    )
    fig_cat_status.update_layout(height=420, xaxis_title="", yaxis_title="Number of Items")
    st.plotly_chart(fig_cat_status, use_container_width=True)

    st.markdown("#### Category Summary Table")
    display_cat = cat_summary.copy()
    display_cat["value_cost"] = display_cat["value_cost"].map(lambda v: f"${v:,.0f}")
    display_cat["value_retail"] = display_cat["value_retail"].map(lambda v: f"${v:,.0f}")
    display_cat["avg_unit_cost"] = display_cat["avg_unit_cost"].map(lambda v: f"${v:,.2f}")
    st.dataframe(display_cat, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 4: Supplier Analysis
# --------------------------------------------------------------------------
with tab_supplier:
    st.subheader("Supplier Analysis")

    sup_summary = df.groupby("supplier", as_index=False).agg(
        total_units=("quantity", "sum"),
        sku_count=("sku", "nunique"),
        value_cost=("inventory_value_cost", "sum"),
        value_retail=("inventory_value_retail", "sum"),
        low_stock_items=("stock_status", lambda s: (s == "Low Stock").sum()),
        out_of_stock_items=("stock_status", lambda s: (s == "Out of Stock").sum()),
    ).sort_values("value_cost", ascending=False)

    s1, s2 = st.columns(2)
    with s1:
        fig_sup_value = px.bar(
            sup_summary,
            x="supplier",
            y="value_cost",
            title="Inventory Value (Cost) by Supplier",
            color="value_cost",
            color_continuous_scale="Blues",
        )
        fig_sup_value.update_layout(height=420, xaxis_title="", yaxis_title="Value at Cost ($)")
        st.plotly_chart(fig_sup_value, use_container_width=True)

    with s2:
        fig_sup_sku = px.bar(
            sup_summary,
            x="supplier",
            y="sku_count",
            title="Number of Distinct SKUs by Supplier",
            color="sku_count",
            color_continuous_scale="Purples",
        )
        fig_sup_sku.update_layout(height=420, xaxis_title="", yaxis_title="SKU Count")
        st.plotly_chart(fig_sup_sku, use_container_width=True)

    st.markdown("#### Supplier Risk (Low / Out of Stock Exposure)")
    fig_sup_risk = px.bar(
        sup_summary,
        x="supplier",
        y=["low_stock_items", "out_of_stock_items"],
        barmode="stack",
        title="Low & Out-of-Stock Items by Supplier",
        color_discrete_map={"low_stock_items": "#ff7f0e", "out_of_stock_items": "#d62728"},
    )
    fig_sup_risk.update_layout(height=420, xaxis_title="", yaxis_title="Number of Items", legend_title="")
    st.plotly_chart(fig_sup_risk, use_container_width=True)

    st.markdown("#### Supplier Summary Table")
    display_sup = sup_summary.copy()
    display_sup["value_cost"] = display_sup["value_cost"].map(lambda v: f"${v:,.0f}")
    display_sup["value_retail"] = display_sup["value_retail"].map(lambda v: f"${v:,.0f}")
    st.dataframe(display_sup, use_container_width=True)

# --------------------------------------------------------------------------
# TAB 5: Inventory Valuation
# --------------------------------------------------------------------------
with tab_valuation:
    st.subheader("Inventory Valuation")

    v1, v2, v3 = st.columns(3)
    v1.metric("Total Value at Cost", f"${total_value_cost:,.0f}")
    v2.metric("Total Value at Retail", f"${total_value_retail:,.0f}")
    v3.metric("Potential Margin", f"${(total_value_retail - total_value_cost):,.0f}")

    col1, col2 = st.columns(2)
    with col1:
        val_by_cat = df.groupby("category", as_index=False)["inventory_value_cost"].sum().sort_values(
            "inventory_value_cost", ascending=False
        )
        fig_treemap = px.treemap(
            df,
            path=["category", "supplier"],
            values="inventory_value_cost",
            title="Inventory Value (Cost) — Category → Supplier",
            color="inventory_value_cost",
            color_continuous_scale="Teal",
        )
        fig_treemap.update_layout(height=450)
        st.plotly_chart(fig_treemap, use_container_width=True)

    with col2:
        top_value_items = df.nlargest(15, "inventory_value_cost").sort_values("inventory_value_cost")
        fig_top_value = px.bar(
            top_value_items,
            x="inventory_value_cost",
            y="product_name",
            orientation="h",
            title="Top 15 Items by Inventory Value (Cost)",
            color="inventory_value_cost",
            color_continuous_scale="Teal",
        )
        fig_top_value.update_layout(height=450, yaxis_title="", xaxis_title="Value at Cost ($)")
        st.plotly_chart(fig_top_value, use_container_width=True)

    st.markdown("#### Value Distribution & Aging")
    col3, col4 = st.columns(2)
    with col3:
        fig_hist = px.histogram(
            df,
            x="inventory_value_cost",
            nbins=30,
            title="Distribution of Item-Level Inventory Value (Cost)",
        )
        fig_hist.update_layout(height=400, xaxis_title="Value at Cost ($)", yaxis_title="Item Count")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col4:
        df["days_since_restock"] = (pd.Timestamp.today().normalize() - df["last_restocked"]).dt.days
        bins = [-1, 30, 60, 90, 180, np.inf]
        labels = ["0-30 days", "31-60 days", "61-90 days", "91-180 days", "180+ days"]
        df["restock_age_bucket"] = pd.cut(df["days_since_restock"], bins=bins, labels=labels)
        aging = df.groupby("restock_age_bucket", observed=True, as_index=False)["inventory_value_cost"].sum()
        fig_aging = px.bar(
            aging,
            x="restock_age_bucket",
            y="inventory_value_cost",
            title="Inventory Value by Time Since Last Restock",
            color="inventory_value_cost",
            color_continuous_scale="Reds",
        )
        fig_aging.update_layout(height=400, xaxis_title="", yaxis_title="Value at Cost ($)")
        st.plotly_chart(fig_aging, use_container_width=True)

    st.markdown("#### Valuation Detail Table")
    st.dataframe(
        df[[
            "sku", "product_name", "category", "supplier", "quantity",
            "unit_cost", "unit_price", "inventory_value_cost",
            "inventory_value_retail", "potential_margin",
        ]].sort_values("inventory_value_cost", ascending=False),
        use_container_width=True,
        height=350,
    )

    csv_export = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered inventory as CSV",
        data=csv_export,
        file_name="inventory_export.csv",
        mime="text/csv",
    )

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Inventory Management Dashboard · Built with Streamlit + Plotly · "
    "Upload your own CSV in the sidebar to replace the sample data."
)
