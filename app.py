import pandas as pd
from catboost import CatBoostRegressor
from dash import Dash, dcc, html, Input, Output
import plotly.express as px

# CONFIG
# Ensure these files are in the ROOT folder (same folder as this script)
DATA_FILE_PATH = "new_predicted.xlsx"
MODEL_FILE_PATH = "final_sales_model_catboost.cbm"

FEATURE_COLS = ["product_id", "dayofmonth", "dayofweek", "month", "year", "price"]
DATE_COLUMN = "Date"

# LOAD DATA + MODEL
df = pd.read_excel(DATA_FILE_PATH)

# Create Date column
df[DATE_COLUMN] = pd.to_datetime(
    df[["year", "month", "dayofmonth"]].rename(columns={"dayofmonth": "day"})
)

# Load CatBoost model
model = CatBoostRegressor()
model.load_model(MODEL_FILE_PATH)

# Predict sales
df["Predicted_Sales"] = model.predict(df[FEATURE_COLS]).round(0)

# Cleanup
df["product_id"] = df["product_id"].astype(str)

# DASH APP
app = Dash(
    __name__,
    external_stylesheets=[
        "https://stackpath.bootstrapcdn.com/bootswatch/4.5.2/flatly/bootstrap.min.css"
    ],
)

# --- CRITICAL FOR RENDER DEPLOYMENT ---
# This exposes the underlying Flask server so Gunicorn can run it.
server = app.server 
# --------------------------------------

unique_products = sorted(df["product_id"].unique())

# LAYOUT
app.layout = html.Div(
    className="container-fluid",
    style={
        "maxWidth": "1400px",
        "margin": "auto",
        "padding": "20px",
        "backgroundColor": "#f8f9fa",
        "minHeight": "100vh",
    },
    children=[
        html.H1(
            "Day-wise Price Sensitivity Dashboard",
            className="text-center my-4 p-3",
            style={
                "color": "#2C3E50",
                "borderBottom": "3px solid #18BC9C",
                "fontFamily": "Georgia, serif",
            },
        ),

        # ---------------- CONTROLS ----------------
        html.Div(
            className="row mb-4 p-4 rounded shadow-sm",
            style={"backgroundColor": "white"},
            children=[
                # Date picker (SINGLE DAY)
                html.Div(
                    className="col-md-6",
                    children=[
                        html.Label(
                            "Select Date:",
                            style={"fontWeight": "bold", "color": "#34495E"},
                        ),
                        dcc.DatePickerSingle(
                            id="date-picker",
                            date=df[DATE_COLUMN].min(),
                            min_date_allowed=df[DATE_COLUMN].min(),
                            max_date_allowed=df[DATE_COLUMN].max(),
                            display_format="YYYY-MM-DD",
                            style={"width": "100%"},
                        ),
                    ],
                ),

                # Product picker
                html.Div(
                    className="col-md-6",
                    children=[
                        html.Label(
                            "Select Product:",
                            style={"fontWeight": "bold", "color": "#34495E"},
                        ),
                        dcc.Dropdown(
                            id="product-dropdown",
                            options=[
                                {"label": p, "value": p} for p in unique_products
                            ],
                            value=unique_products[0],
                            clearable=False,
                        ),
                    ],
                ),
            ],
        ),

        # ---------------- GRAPH ----------------
        html.Div(
            className="row",
            children=[
                html.Div(
                    className="col-12",
                    style={
                        "backgroundColor": "white",
                        "padding": "20px",
                        "borderRadius": "5px",
                        "boxShadow": "0 4px 8px rgba(0,0,0,0.1)",
                    },
                    children=[
                        dcc.Graph(
                            id="sales-price-graph",
                            style={"height": "65vh"},
                        )
                    ],
                )
            ],
        ),
    ],
)

# CALLBACK (ONE PRODUCT + ONE DAY ONLY)
@app.callback(
    Output("sales-price-graph", "figure"),
    [
        Input("date-picker", "date"),
        Input("product-dropdown", "value"),
    ],
)
def update_graph(selected_date, selected_product):

    if not selected_date or not selected_product:
        return px.line(title="Please select a product and a date")

    selected_date = pd.to_datetime(selected_date)

    # Filter EXACT day & product
    dff = df[
        (df[DATE_COLUMN] == selected_date)
        & (df["product_id"] == selected_product)
    ].copy()

    if dff.empty:
        return px.line(title="No data for selected date/product")

    # Sort for smooth curve
    dff = dff.sort_values("price")

    # Smooth demand curve
    fig = px.line(
        dff,
        x="price",
        y="Predicted_Sales",
        line_shape="spline",
        template="plotly_white",
        hover_data=["price", "Predicted_Sales"],
        title=f"Predicted Sales vs Price — {selected_product} ({selected_date.date()})",
    )

    fig.update_traces(line=dict(width=3))
    fig.update_xaxes(title_text="Price (USD)", showgrid=True, gridcolor="#EAEAEA")
    fig.update_yaxes(title_text="Predicted Daily Sales", showgrid=True, gridcolor="#EAEAEA")

    return fig

# RUN APP
if __name__ == "__main__":
    # Debug is False for production
    app.run(debug=False)
