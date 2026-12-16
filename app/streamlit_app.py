import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# ============================================================
# PROJECT PATHS AND MODEL IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import load_model, predict_late_delivery


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NEXUS | Supply Chain Intelligence",
    page_icon="📦",
    layout="wide"
)


# ============================================================
# SHARED MODEL CATEGORY LOADER
# ============================================================

@st.cache_resource
def get_model_and_categories():
    """
    Load the trained model once and retrieve the categories
    used by its fitted OneHotEncoder.
    """
    model = load_model()
    preprocessor = model.named_steps["preprocessor"]

    categorical_columns = next(
        columns
        for name, transformer, columns in preprocessor.transformers_
        if name == "cat"
    )

    encoder = preprocessor.named_transformers_["cat"]

    category_options = {
        column: sorted(categories.tolist())
        for column, categories in zip(
            categorical_columns,
            encoder.categories_
        )
    }

    return model, category_options


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📦 NEXUS")
st.sidebar.caption("Supply Chain Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Late Delivery Prediction",
        "Batch Prediction",
        "Model Insights"
    ]
)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title("NEXUS")
    st.subheader("Supply Chain Intelligence Platform")

    st.write(
        "Connecting data. Predicting risks. "
        "Enabling smarter decisions."
    )

    st.divider()

    st.header("Late Delivery Intelligence")

    st.write(
        "NEXUS uses machine learning to analyse "
        "supply chain orders and predict late-delivery risks."
    )

    st.subheader("Model Performance")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", "60.13%")
    col2.metric("Precision", "59.08%")
    col3.metric("Recall", "99.53%")
    col4.metric("F1 Score", "74.15%")
    col5.metric("ROC-AUC", "77.83%")

    st.divider()

    st.subheader("Project Technology Stack")

    st.write(
        "Python | PostgreSQL | SQL | Power BI | "
        "Pandas | Scikit-learn | XGBoost | SHAP | Streamlit"
    )

    st.info(
        "The model prioritizes late-delivery recall but "
        "generates many false positives. It is an "
        "experimental portfolio model."
    )


# ============================================================
# SINGLE ORDER PREDICTION PAGE
# ============================================================

elif page == "Late Delivery Prediction":

    st.title("Late Delivery Prediction")

    st.write(
        "Enter order information to estimate "
        "the model's late-delivery risk score."
    )

    st.warning(
        "Predictions are based on patterns in the DataCo dataset. "
        "This is an experimental portfolio model, not a "
        "production-ready delivery guarantee."
    )

    try:
        model, category_options = get_model_and_categories()

        # Retrieve categories directly from the fitted model.
        market_options = category_options["market"]
        region_options = category_options["order_region"]
        country_options = category_options["order_country"]
        segment_options = category_options["customer_segment"]

        with st.form("prediction_form"):

            # ------------------------------------------------
            # SHIPPING INFORMATION
            # ------------------------------------------------

            st.subheader("Shipping Information")

            col1, col2 = st.columns(2)

            with col1:

                scheduled_shipping_days = st.selectbox(
                    "Scheduled Shipping Days",
                    [0, 1, 2, 4],
                    index=3
                )

                default_market_index = (
                    market_options.index("LATAM")
                    if "LATAM" in market_options
                    else 0
                )

                market = st.selectbox(
                    "Market",
                    market_options,
                    index=default_market_index
                )

            with col2:

                default_region_index = (
                    region_options.index("Central America")
                    if "Central America" in region_options
                    else 0
                )

                order_region = st.selectbox(
                    "Order Region",
                    region_options,
                    index=default_region_index
                )

                default_country_index = (
                    country_options.index("Estados Unidos")
                    if "Estados Unidos" in country_options
                    else 0
                )

                order_country = st.selectbox(
                    "Order Country",
                    country_options,
                    index=default_country_index
                )

            st.divider()

            # ------------------------------------------------
            # CUSTOMER INFORMATION
            # ------------------------------------------------

            st.subheader("Customer Information")

            default_segment_index = (
                segment_options.index("Consumer")
                if "Consumer" in segment_options
                else 0
            )

            customer_segment = st.selectbox(
                "Customer Segment",
                segment_options,
                index=default_segment_index
            )

            st.divider()

            # ------------------------------------------------
            # ORDER DETAILS
            # ------------------------------------------------

            st.subheader("Order Details")

            col3, col4 = st.columns(2)

            with col3:

                total_items = st.number_input(
                    "Total Items",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

                total_quantity = st.number_input(
                    "Total Quantity",
                    min_value=1,
                    max_value=24,
                    value=3,
                    step=1
                )

                distinct_categories = st.number_input(
                    "Distinct Categories",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

                distinct_departments = st.number_input(
                    "Distinct Departments",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

                distinct_products = st.number_input(
                    "Distinct Products",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1
                )

            with col4:

                total_sales = st.number_input(
                    "Total Sales",
                    min_value=0.0,
                    value=500.0,
                    step=10.0
                )

                total_revenue = st.number_input(
                    "Total Revenue",
                    min_value=0.0,
                    value=450.0,
                    step=10.0
                )

                total_discount = st.number_input(
                    "Total Discount",
                    min_value=0.0,
                    value=50.0,
                    step=5.0
                )

                average_product_price = st.number_input(
                    "Average Product Price",
                    min_value=0.0,
                    value=150.0,
                    step=10.0
                )

            st.divider()

            # ------------------------------------------------
            # ORDER DATE AND TIME
            # ------------------------------------------------

            st.subheader("Order Date and Time")

            col5, col6 = st.columns(2)

            with col5:

                selected_order_date = st.date_input(
                    "Order Date",
                    value=date(2017, 6, 15),
                    min_value=date(2015, 1, 1),
                    max_value=date(2018, 1, 31),
                    format="YYYY-MM-DD"
                )

            with col6:

                order_hour = st.selectbox(
                    "Order Hour",
                    list(range(24)),
                    index=11
                )

            # Derive date features from the selected date.
            order_year = selected_order_date.year
            order_month = selected_order_date.month
            order_day = selected_order_date.day
            order_day_of_week = selected_order_date.weekday()

            st.caption(
                "Day of week: "
                f"{selected_order_date.strftime('%A')} "
                "(calculated automatically)"
            )

            st.divider()

            submitted = st.form_submit_button(
                "Predict Delivery Risk",
                use_container_width=True
            )

        # ----------------------------------------------------
        # PREDICTION PROCESSING
        # ----------------------------------------------------

        if submitted:

            input_data = pd.DataFrame([{
                "scheduled_shipping_days": scheduled_shipping_days,
                "market": market,
                "order_region": order_region,
                "order_country": order_country,
                "customer_segment": customer_segment,
                "total_items": total_items,
                "total_quantity": total_quantity,
                "distinct_categories": distinct_categories,
                "distinct_departments": distinct_departments,
                "distinct_products": distinct_products,
                "total_sales": total_sales,
                "total_revenue": total_revenue,
                "total_discount": total_discount,
                "average_product_price": average_product_price,
                "order_year": order_year,
                "order_month": order_month,
                "order_day": order_day,
                "order_day_of_week": order_day_of_week,
                "order_hour": order_hour
            }])

            result = predict_late_delivery(input_data)

            score = result[
                "Late_Delivery_Probability"
            ].iloc[0]

            prediction = result[
                "Predicted_Status"
            ].iloc[0]

            st.divider()
            st.subheader("Prediction Result")

            st.metric(
                "Model Late-Delivery Score",
                f"{score:.2%}"
            )

            if prediction == "Late":
                st.error("Predicted Status: Late Delivery")
            else:
                st.success("Predicted Status: Non-Late")

            st.caption(
                "Classification threshold: 30%. This score is not "
                "a calibrated real-world probability. The selected "
                "threshold produces many false positives."
            )

            with st.expander("View submitted order information"):
                st.dataframe(
                    input_data,
                    use_container_width=True
                )

    except Exception as error:
        st.error(f"Unable to load or run the prediction page: {error}")


# ============================================================
# BATCH PREDICTION PAGE
# ============================================================

elif page == "Batch Prediction":

    st.title("Batch Delivery Prediction")

    st.write(
        "Upload a CSV file containing order information "
        "to predict late-delivery risks for multiple orders."
    )

    st.warning(
        "The uploaded CSV must contain the same 19 input features "
        "used to train the model. Do not include target or "
        "post-delivery outcome columns as model inputs."
    )

    st.divider()

    st.subheader("Upload Order Data")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            batch_data = pd.read_csv(uploaded_file)

            st.success("CSV file uploaded successfully!")

            st.subheader("Uploaded Data Preview")

            st.dataframe(
                batch_data.head(10),
                use_container_width=True
            )

            st.write(f"Total Orders: {len(batch_data):,}")

            if st.button(
                "Predict All Orders",
                use_container_width=True
            ):

                predictions = predict_late_delivery(batch_data)

                results = pd.concat(
                    [
                        batch_data.reset_index(drop=True),
                        predictions.reset_index(drop=True)
                    ],
                    axis=1
                )

                st.success("Predictions completed successfully!")

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                total_orders = len(results)

                late_orders = (
                    results["Predicted_Status"] == "Late"
                ).sum()

                non_late_orders = total_orders - late_orders

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Orders", total_orders)
                col2.metric("Predicted Late", late_orders)
                col3.metric("Predicted Non-Late", non_late_orders)

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="nexus_batch_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"Unable to process CSV file: {error}")


# ============================================================
# MODEL INSIGHTS PAGE
# ============================================================

elif page == "Model Insights":

    st.title("Model Insights")

    st.write(
        "Explore the performance, prediction behaviour "
        "and explainability of the NEXUS XGBoost model."
    )

    st.divider()

    REPORTS_DIR = PROJECT_ROOT / "reports"

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Model Evaluation Metrics")

    metrics_path = REPORTS_DIR / "model_evaluation_metrics.csv"

    if metrics_path.exists():

        metrics_df = pd.read_csv(metrics_path)

        col1, col2, col3, col4, col5 = st.columns(5)
        metric_columns = [col1, col2, col3, col4, col5]

        for column, (_, row) in zip(
            metric_columns,
            metrics_df.iterrows()
        ):
            column.metric(
                str(row["Metric"]),
                f"{row['Score']:.2%}"
            )

    else:
        st.warning(
            f"Model evaluation report not found: {metrics_path}"
        )

    st.divider()

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    st.subheader("Confusion Matrix")

    confusion_path = REPORTS_DIR / "confusion_matrix.csv"

    if confusion_path.exists():

        confusion_df = pd.read_csv(
            confusion_path,
            index_col=0
        )

        st.dataframe(
            confusion_df,
            use_container_width=True
        )

        st.caption(
            "The matrix shows correct predictions and "
            "false alarms for the final test dataset."
        )

    else:
        st.warning(
            f"Confusion matrix report not found: {confusion_path}"
        )

    st.divider()

    # --------------------------------------------------------
    # SHAP FEATURE IMPORTANCE
    # --------------------------------------------------------

    st.subheader("SHAP Feature Importance")

    shap_path = REPORTS_DIR / "shap_feature_importance.csv"

    if shap_path.exists():

        shap_df = pd.read_csv(shap_path)

        shap_df["Feature"] = (
            shap_df["Feature"]
            .astype(str)
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
        )

        top_features = (
            shap_df.head(15)
            .sort_values(
                "Mean_SHAP_Importance",
                ascending=True
            )
        )

        st.bar_chart(
            top_features.set_index("Feature")[
                "Mean_SHAP_Importance"
            ],
            horizontal=True
        )

        st.caption(
            "Mean absolute SHAP values show how strongly "
            "features contribute to model predictions on "
            "the validation sample. They do not indicate causation."
        )

    else:
        st.warning(
            f"SHAP feature importance report not found: {shap_path}"
        )

    st.divider()

    # --------------------------------------------------------
    # MODEL LIMITATIONS
    # --------------------------------------------------------

    st.subheader("Model Limitations")

    st.warning(
        """
        - The model was trained using the DataCo supply chain dataset.
        - Final test accuracy is approximately 60.13%.
        - The selected 0.30 threshold produces many false positives.
        - The model's scores are not calibrated probabilities.
        - Scheduled shipping days dominate model explanations.
        - Results should not be treated as production-ready decisions.
        """
    )
