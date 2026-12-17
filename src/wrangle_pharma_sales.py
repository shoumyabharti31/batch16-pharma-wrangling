#########################################################################
#
# Script name: wrangle_pharma_sales.py
#
# Objective:
# To automate multi-source pharmaceutical sales data ingestion,
# standardization, validation, quarantine processing, data merging,
# business rule transformations, revenue calculations, and database
# loading using Python and Pandas.
#
# Created By: Shoumya Bharti
#
# Created Date: 17/12/2026
#
# Modified Date:
#
# Comment:
# This script reads ERP pharmacy orders, field sales adjustments,
# and drug pricing master data from three separate CSV files.
# It standardizes identifiers, removes duplicate orders, quarantines
# invalid records, applies field sales overrides, calculates commercial
# net revenue, generates territory performance summaries, and loads
# the processed results into relational database tables.
#
#########################################################################


#########################################################################
#
# PSEUDOCODE:
#
# Step 1: Import the required Python libraries.
# Step 2: Read configuration settings and define project paths.
# Step 3: Configure logging for the console and log file.
# Step 4: Create the database connection and initialize tables.
# Step 5: Read the three input CSV files.
# Step 6: Standardize text and remove duplicate ERP orders.
# Step 7: Validate orders and move rejected records to quarantine.
# Step 8: Merge valid orders with drug pricing and field adjustments.
# Step 9: Apply status, date, rebate, and revenue business rules.
# Step 10: Generate the territory performance summary.
# Step 11: Load all three output datasets into the database.
# Step 12: Log completion and close the database connection.
#
#########################################################################


# STEP 1: Import the required Python libraries.

import configparser
import logging
import re
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from sqlalchemy import URL, create_engine, text


# STEP 2: Define the project directory and read configuration settings.

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_FILE = BASE_DIR / "config" / "settings.ini"


def load_config():
    """
    Read database, path, and business-rule settings
    from config/settings.ini.
    """

    config = configparser.ConfigParser()

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_FILE}"
        )

    config.read(CONFIG_FILE, encoding="utf-8")

    required_sections = [
        "database",
        "paths",
        "business_rules"
    ]

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing [{section}] section in settings.ini"
            )

    return config


# STEP 3: Configure logging.

def setup_logging(log_file):
    """
    Send log messages to both the terminal and log file.
    """

    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("pharma_wrangle")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Remove existing handlers to avoid duplicate log messages.
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    log_format = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    # Log messages in the terminal.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)

    # Log messages in the log file.
    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8"
    )
    file_handler.setFormatter(log_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# STEP 4: Create the database engine.

def create_database_engine(config):
    """
    Establish a SQLAlchemy connection.

    PostgreSQL is used by default.
    An optional database URL can be supplied in settings.ini
    if SQLite is required instead.
    """

    db_config = config["database"]

    database_url = db_config.get("url", "").strip()

    if database_url:
        engine = create_engine(database_url)

    else:
        database_url = URL.create(
            drivername="postgresql+psycopg2",
            username=db_config["user"],
            password=db_config["password"],
            host=db_config["host"],
            port=db_config.getint("port"),
            database=db_config["dbname"]
        )

        engine = create_engine(database_url)

    # Test the database connection.
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return engine


# STEP 5: Initialize the database tables using the SQL file.

def initialize_database(engine, sql_file, logger):
    """
    Read and execute the SQL schema file.

    SQLite requires SERIAL PRIMARY KEY to be converted
    into INTEGER PRIMARY KEY AUTOINCREMENT.
    """

    if not sql_file.exists():
        raise FileNotFoundError(
            f"SQL schema file not found: {sql_file}"
        )

    schema_sql = sql_file.read_text(encoding="utf-8")

    # Make the schema compatible with SQLite when necessary.
    if engine.dialect.name == "sqlite":
        schema_sql = re.sub(
            r"\bSERIAL\s+PRIMARY\s+KEY\b",
            "INTEGER PRIMARY KEY AUTOINCREMENT",
            schema_sql,
            flags=re.IGNORECASE
        )

    # Execute each CREATE TABLE statement.
    statements = [
        statement.strip()
        for statement in schema_sql.split(";")
        if statement.strip()
    ]

    with engine.begin() as connection:
        for statement in statements:
            connection.exec_driver_sql(statement)

    logger.info("Database tables initialized successfully.")

    logger.info(
        "Verified wrangled_specialty_sales, "
        "quarantine_rejected_orders, and "
        "territory_performance_summary."
    )


# STEP 6: Read the input CSV files.

def read_csv_file(file_path, required_columns, logger):
    """
    Read a CSV file and check that all required columns exist.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input CSV file not found: {file_path}"
        )

    try:
        dataframe = pd.read_csv(
            file_path,
            dtype=str,
            keep_default_na=False
        )

    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"The CSV file is empty: {file_path.name}"
        ) from error

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing columns: "
            f"{missing_columns}"
        )

    logger.info(
        "%s loaded: %s records",
        file_path.name,
        len(dataframe)
    )

    return dataframe


def load_input_files(incoming_dir, logger):
    """
    Load ERP orders, field adjustments, and drug pricing data.
    """

    erp_columns = [
        "order_id",
        "hcp_id",
        "hcp_name",
        "territory",
        "drug_code",
        "vials_qty",
        "erp_rebate_pct",
        "order_date",
        "erp_status"
    ]

    adjustment_columns = [
        "order_id",
        "override_rebate_pct",
        "override_status",
        "sales_rep_notes"
    ]

    pricing_columns = [
        "drug_code",
        "brand_name",
        "therapeutic_area",
        "wac_unit_price",
        "requires_cold_chain"
    ]

    erp = read_csv_file(
        incoming_dir / "erp_pharmacy_orders.csv",
        erp_columns,
        logger
    )

    adjustments = read_csv_file(
        incoming_dir / "field_sales_adjustments.csv",
        adjustment_columns,
        logger
    )

    pricing = read_csv_file(
        incoming_dir / "drug_pricing_master.csv",
        pricing_columns,
        logger
    )

    return erp, adjustments, pricing


# STEP 7: Standardize text columns.

def standardize_text(dataframe):
    """
    Strip whitespace from text columns and replace empty
    strings with missing values.

    Convert identifiers and categorical columns to uppercase.
    Convert HCP names to uppercase consistently.
    """

    dataframe = dataframe.copy()

    for column in dataframe.columns:

        dataframe[column] = (
            dataframe[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    uppercase_columns = [
        "order_id",
        "hcp_id",
        "drug_code",
        "territory",
        "erp_status",
        "override_status"
    ]

    for column in uppercase_columns:
        if column in dataframe.columns:
            dataframe[column] = (
                dataframe[column].str.upper()
            )

    if "hcp_name" in dataframe.columns:
        dataframe["hcp_name"] = (
            dataframe["hcp_name"].str.upper()
        )

    return dataframe


# STEP 8: Convert numeric and Boolean columns.

def prepare_reference_data(erp, adjustments, pricing):
    """
    Convert quantity, rebate, price, and cold-chain columns
    into appropriate data types.
    """

    erp = erp.copy()
    adjustments = adjustments.copy()
    pricing = pricing.copy()

    # Convert ERP quantity and rebate columns.
    erp["vials_qty"] = pd.to_numeric(
        erp["vials_qty"],
        errors="coerce"
    )

    erp["erp_rebate_pct"] = pd.to_numeric(
        erp["erp_rebate_pct"],
        errors="coerce"
    )

    # Convert field adjustment rebate.
    adjustments["override_rebate_pct"] = pd.to_numeric(
        adjustments["override_rebate_pct"],
        errors="coerce"
    )

    # Convert drug unit price.
    pricing["wac_unit_price"] = pd.to_numeric(
        pricing["wac_unit_price"],
        errors="coerce"
    )

    if pricing["wac_unit_price"].isna().any():
        raise ValueError(
            "Drug pricing master contains a missing or invalid "
            "wac_unit_price."
        )

    # Convert cold-chain values into actual Boolean values.
    cold_chain_mapping = {
        "TRUE": True,
        "FALSE": False,
        "YES": True,
        "NO": False,
        "1": True,
        "0": False
    }

    pricing["requires_cold_chain"] = (
        pricing["requires_cold_chain"]
        .str.upper()
        .map(cold_chain_mapping)
    )

    if pricing["requires_cold_chain"].isna().any():
        raise ValueError(
            "Drug pricing master contains an invalid "
            "requires_cold_chain value."
        )

    # The drug master must have unique drug codes.
    if pricing["drug_code"].duplicated().any():
        raise ValueError(
            "Duplicate drug_code values found in drug pricing master."
        )

    # An order ID is required for deduplication and database loading.
    if erp["order_id"].isna().any():
        raise ValueError(
            "ERP data contains a missing order_id. "
            "The order cannot be uniquely identified."
        )

    return erp, adjustments, pricing


# STEP 9: Deduplicate ERP orders.

def deduplicate_erp_orders(erp, logger):
    """
    Keep the last occurrence of each order_id.
    """

    erp = erp.drop_duplicates(
        subset=["order_id"],
        keep="last"
    ).copy()

    logger.info(
        "Unique ERP orders after deduplication: %s",
        len(erp)
    )

    return erp


# STEP 10: Validate ERP orders and quarantine rejected records.

def quarantine_invalid_orders(erp, pricing, logger):
    """
    Apply quarantine rules in the required priority:

    1. Missing HCP ID.
    2. Invalid or non-positive vial quantity.
    3. Unknown or missing drug code.
    """

    erp = erp.copy()

    rejection_reason = pd.Series(
        pd.NA,
        index=erp.index,
        dtype="string"
    )

    # Rule 1: Missing mandatory HCP ID.
    missing_hcp = erp["hcp_id"].isna()

    rejection_reason.loc[missing_hcp] = (
        "Missing mandatory HCP ID"
    )

    # Rule 2: Missing, invalid, zero, or negative quantity.
    invalid_quantity = (
        pd.to_numeric(
            erp["vials_qty"],
            errors="coerce"
        ).isna()
        |
        (
            pd.to_numeric(
                erp["vials_qty"],
                errors="coerce"
            ) <= 0
        )
    )

    invalid_quantity = (
        invalid_quantity
        & rejection_reason.isna()
    )

    rejection_reason.loc[invalid_quantity] = (
        "Invalid non-positive vial quantity"
    )

    # Rule 3: Drug code not found in the pricing master.
    known_drug_codes = set(
        pricing["drug_code"].dropna()
    )

    unknown_drug = (
        ~erp["drug_code"].isin(known_drug_codes)
    )

    unknown_drug = (
        unknown_drug
        & rejection_reason.isna()
    )

    rejection_reason.loc[unknown_drug] = (
        "Unknown or missing drug code"
    )

    # Separate rejected records.
    rejected = erp.loc[
        rejection_reason.notna()
    ].copy()

    rejected["rejection_reason"] = (
        rejection_reason.loc[rejected.index]
    )

    quarantine = rejected[
        [
            "order_id",
            "hcp_id",
            "drug_code",
            "vials_qty",
            "rejection_reason"
        ]
    ].copy()

    quarantine.columns = [
        "raw_order_id",
        "raw_hcp_id",
        "raw_drug_code",
        "raw_vials_qty",
        "rejection_reason"
    ]

    # Keep only valid records for further processing.
    valid_orders = erp.loc[
        rejection_reason.isna()
    ].copy()

    valid_orders["vials_qty"] = (
        valid_orders["vials_qty"].astype(int)
    )

    logger.info(
        "Valid orders after quarantine: %s",
        len(valid_orders)
    )

    logger.info(
        "Rejected orders sent to quarantine: %s",
        len(quarantine)
    )

    return valid_orders, quarantine


# STEP 11: Merge ERP orders with pricing and field adjustments.

def merge_data(valid_orders, adjustments, pricing, logger):
    """
    Perform left joins using standardized order and drug IDs.

    Field adjustments are deduplicated by order_id.
    Orphan adjustments are excluded from the ERP-based result.
    """

    adjustments = adjustments.drop_duplicates(
        subset=["order_id"],
        keep="last"
    ).copy()

    # Count field adjustments that do not match any ERP order.
    orphan_adjustments = adjustments.loc[
        ~adjustments["order_id"].isin(
            valid_orders["order_id"]
        )
    ]

    logger.info(
        "Unmatched field adjustment records: %s",
        len(orphan_adjustments)
    )

    # Left join with drug pricing master.
    merged = pd.merge(
        valid_orders,
        pricing,
        on="drug_code",
        how="left",
        validate="many_to_one"
    )

    logger.info(
        "ERP orders successfully merged with drug pricing master."
    )

    # Left join with field sales adjustments.
    merged = pd.merge(
        merged,
        adjustments[
            [
                "order_id",
                "override_rebate_pct",
                "override_status"
            ]
        ],
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    logger.info(
        "Field sales adjustments merged successfully."
    )

    return merged


# STEP 12: Apply business rules and calculate revenue.

def apply_business_rules(merged, config, logger):
    """
    Apply status overrides, date parsing, rebate capping,
    cold-chain fees, revenue calculations, and revenue tiers.
    """

    merged = merged.copy()

    rules = config["business_rules"]

    max_rebate = rules.getfloat(
        "max_allowed_rebate_pct"
    )

    cold_chain_fee_per_vial = rules.getfloat(
        "cold_chain_surcharge_per_vial"
    )

    platinum_threshold = rules.getfloat(
        "platinum_order_threshold"
    )

    gold_threshold = rules.getfloat(
        "gold_order_threshold"
    )

    # ---------------------------------------------------------
    # 12.1 Resolve effective order status.
    # Field override takes priority over ERP status.
    # ---------------------------------------------------------

    merged["order_status"] = (
        merged["override_status"]
        .combine_first(merged["erp_status"])
    )

    # Remove cancelled orders from the billing dataset.
    merged = merged.loc[
        merged["order_status"] != "CANCELLED"
    ].copy()

    logger.info(
        "Billable orders after excluding cancelled orders: %s",
        len(merged)
    )

    # Ensure required fields are available for billing.
    required_billing_columns = [
        "order_id",
        "hcp_id",
        "hcp_name",
        "territory",
        "drug_code",
        "brand_name",
        "therapeutic_area",
        "requires_cold_chain",
        "vials_qty",
        "wac_unit_price",
        "order_date",
        "order_status"
    ]

    for column in required_billing_columns:
        if merged[column].isna().any():
            raise ValueError(
                f"Missing required billing value in column: {column}"
            )

    # ---------------------------------------------------------
    # 12.2 Parse mixed date formats.
    # ---------------------------------------------------------

    parsed_dates = pd.to_datetime(
        merged["order_date"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    if parsed_dates.isna().any():
        raise ValueError(
            "One or more billable orders contain an invalid order_date."
        )

    # Store as Python date objects for the SQL DATE column.
    merged["order_date"] = parsed_dates.dt.date

    # ---------------------------------------------------------
    # 12.3 Resolve and cap rebate percentages.
    # Field override takes priority over ERP rebate.
    # If both are missing, use 0.0.
    # ---------------------------------------------------------

    base_rebate = (
        merged["override_rebate_pct"]
        .combine_first(merged["erp_rebate_pct"])
        .fillna(0.0)
    )

    merged["applied_rebate_pct"] = np.minimum(
        base_rebate,
        max_rebate
    ).round(2)

    # ---------------------------------------------------------
    # 12.4 Calculate gross revenue.
    # ---------------------------------------------------------

    merged["gross_amount"] = (
        merged["vials_qty"]
        * merged["wac_unit_price"]
    ).round(2)

    # ---------------------------------------------------------
    # 12.5 Calculate rebate amount.
    # ---------------------------------------------------------

    merged["rebate_amount"] = (
        merged["gross_amount"]
        * merged["applied_rebate_pct"]
        / 100.0
    ).round(2)

    # ---------------------------------------------------------
    # 12.6 Calculate cold-chain handling fee.
    # ---------------------------------------------------------

    merged["cold_chain_fee"] = np.where(
        merged["requires_cold_chain"],
        merged["vials_qty"] * cold_chain_fee_per_vial,
        0.0
    )

    merged["cold_chain_fee"] = (
        merged["cold_chain_fee"].round(2)
    )

    # ---------------------------------------------------------
    # 12.7 Calculate final net revenue.
    # ---------------------------------------------------------

    merged["final_net_revenue"] = (
        merged["gross_amount"]
        - merged["rebate_amount"]
        + merged["cold_chain_fee"]
    ).round(2)

    # ---------------------------------------------------------
    # 12.8 Assign revenue tiers using np.select.
    # ---------------------------------------------------------

    conditions = [
        merged["final_net_revenue"] >= platinum_threshold,
        merged["final_net_revenue"] >= gold_threshold
    ]

    tier_choices = [
        "PLATINUM",
        "GOLD"
    ]

    merged["revenue_tier"] = np.select(
        conditions,
        tier_choices,
        default="STANDARD"
    )

    # Convert quantity to integer for database storage.
    merged["vials_qty"] = (
        merged["vials_qty"].astype(int)
    )

    logger.info(
        "Revenue calculations completed for %s orders.",
        len(merged)
    )

    return merged


# STEP 13: Generate the territory performance summary.

def generate_territory_summary(sales, logger):
    """
    Group final billable orders by territory and calculate
    the required performance metrics.
    """

    summary_data = sales.copy()

    # Count vials that require cold-chain handling.
    summary_data["cold_chain_vials_calc"] = np.where(
        summary_data["requires_cold_chain"],
        summary_data["vials_qty"],
        0
    )

    summary = (
        summary_data
        .groupby("territory", as_index=False)
        .agg(
            total_valid_orders=("order_id", "count"),

            delivered_orders=(
                "order_status",
                lambda status: (
                    status == "DELIVERED"
                ).sum()
            ),

            total_vials_sold=("vials_qty", "sum"),

            cold_chain_vials=(
                "cold_chain_vials_calc",
                "sum"
            ),

            total_net_revenue=(
                "final_net_revenue",
                "sum"
            )
        )
    )

    # Round total revenue to two decimal places.
    summary["total_net_revenue"] = (
        summary["total_net_revenue"].round(2)
    )

    # Calculate average revenue per order.
    summary["avg_order_revenue"] = (
        summary["total_net_revenue"]
        / summary["total_valid_orders"]
    ).round(2)

    # Keep integer columns as integers.
    integer_columns = [
        "total_valid_orders",
        "delivered_orders",
        "total_vials_sold",
        "cold_chain_vials"
    ]

    for column in integer_columns:
        summary[column] = summary[column].astype(int)

    summary = summary.sort_values(
        by="territory"
    ).reset_index(drop=True)

    logger.info(
        "Territory performance summary generated: %s records.",
        len(summary)
    )

    return summary


# STEP 14: Prepare final output columns.

def prepare_output_data(sales, quarantine, summary):
    """
    Select the exact columns required by the SQL tables.
    """

    sales_columns = [
        "order_id",
        "hcp_id",
        "hcp_name",
        "territory",
        "drug_code",
        "brand_name",
        "therapeutic_area",
        "requires_cold_chain",
        "vials_qty",
        "wac_unit_price",
        "applied_rebate_pct",
        "gross_amount",
        "rebate_amount",
        "cold_chain_fee",
        "final_net_revenue",
        "order_date",
        "order_status",
        "revenue_tier"
    ]

    sales = sales[sales_columns].copy()

    quarantine = quarantine[
        [
            "raw_order_id",
            "raw_hcp_id",
            "raw_drug_code",
            "raw_vials_qty",
            "rejection_reason"
        ]
    ].copy()

    summary = summary[
        [
            "territory",
            "total_valid_orders",
            "delivered_orders",
            "total_vials_sold",
            "cold_chain_vials",
            "total_net_revenue",
            "avg_order_revenue"
        ]
    ].copy()

    return sales, quarantine, summary


# STEP 15: Load transformed data into the database.

def make_sql_ready(dataframe):
    """
    Convert missing pandas values into Python None values
    before passing records to SQLAlchemy.
    """

    return dataframe.astype(object).where(
        pd.notna(dataframe),
        None
    )


def save_to_database(
    engine,
    sales,
    quarantine,
    summary,
    logger
):
    """
    Replace existing target data and insert the latest results.

    PostgreSQL uses TRUNCATE with RESTART IDENTITY.
    SQLite uses DELETE and resets its quarantine sequence.
    """

    with engine.begin() as connection:

        if engine.dialect.name == "postgresql":

            connection.execute(
                text(
                    """
                    TRUNCATE TABLE
                        wrangled_specialty_sales,
                        quarantine_rejected_orders,
                        territory_performance_summary
                    RESTART IDENTITY
                    """
                )
            )

        elif engine.dialect.name == "sqlite":

            connection.execute(
                text(
                    "DELETE FROM wrangled_specialty_sales"
                )
            )

            connection.execute(
                text(
                    "DELETE FROM quarantine_rejected_orders"
                )
            )

            connection.execute(
                text(
                    "DELETE FROM territory_performance_summary"
                )
            )

            connection.execute(
                text(
                    """
                    DELETE FROM sqlite_sequence
                    WHERE name = 'quarantine_rejected_orders'
                    """
                )
            )

        else:
            raise ValueError(
                f"Unsupported database dialect: {engine.dialect.name}"
            )

        # Insert final sales records.
        make_sql_ready(sales).to_sql(
            name="wrangled_specialty_sales",
            con=connection,
            if_exists="append",
            index=False
        )

        # Insert rejected records.
        make_sql_ready(quarantine).to_sql(
            name="quarantine_rejected_orders",
            con=connection,
            if_exists="append",
            index=False
        )

        # Insert territory summary records.
        make_sql_ready(summary).to_sql(
            name="territory_performance_summary",
            con=connection,
            if_exists="append",
            index=False
        )

    logger.info(
        "Sales records loaded: %s",
        len(sales)
    )

    logger.info(
        "Quarantine records loaded: %s",
        len(quarantine)
    )

    logger.info(
        "Territory summary records loaded: %s",
        len(summary)
    )

    logger.info(
        "All database records committed successfully."
    )


# STEP 16: Main execution function.

def main():

    engine = None

    try:

        # Load configuration.
        config = load_config()

        # Resolve paths from the project root.
        path_config = config["paths"]

        incoming_dir = (
            BASE_DIR / path_config["incoming_dir"]
        )

        sql_file = (
            BASE_DIR / path_config["sql_init_file"]
        )

        log_file = (
            BASE_DIR / path_config["log_file"]
        )

        # Configure logging.
        logger = setup_logging(log_file)

        logger.info(
            "Pharma Sales Data Wrangling Pipeline initialized."
        )

        logger.info("=" * 55)
        logger.info("PHARMA SALES DATA WRANGLING STARTED")
        logger.info("=" * 55)

        # Create database connection.
        engine = create_database_engine(config)

        logger.info(
            "Connected to %s successfully.",
            engine.dialect.name
        )

        # Initialize target tables.
        initialize_database(
            engine,
            sql_file,
            logger
        )

        # Read all three input files.
        erp, adjustments, pricing = load_input_files(
            incoming_dir,
            logger
        )

        # Standardize text in all datasets.
        erp = standardize_text(erp)
        adjustments = standardize_text(adjustments)
        pricing = standardize_text(pricing)

        logger.info("Data standardization completed.")

        # Convert numeric and Boolean columns.
        erp, adjustments, pricing = prepare_reference_data(
            erp,
            adjustments,
            pricing
        )

        # Deduplicate ERP orders.
        erp = deduplicate_erp_orders(
            erp,
            logger
        )

        # Validate records and create quarantine dataset.
        valid_orders, quarantine = quarantine_invalid_orders(
            erp,
            pricing,
            logger
        )

        # Merge valid orders with pricing and adjustments.
        merged = merge_data(
            valid_orders,
            adjustments,
            pricing,
            logger
        )

        # Apply business rules and calculate revenue.
        sales = apply_business_rules(
            merged,
            config,
            logger
        )

        # Generate territory summary.
        summary = generate_territory_summary(
            sales,
            logger
        )

        # Prepare final output datasets.
        sales, quarantine, summary = prepare_output_data(
            sales,
            quarantine,
            summary
        )

        # Persist all three datasets.
        save_to_database(
            engine,
            sales,
            quarantine,
            summary,
            logger
        )

        logger.info("=" * 55)
        logger.info("DATA WRANGLING PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 55)

        return 0

    except Exception:

        if "logger" in locals():
            logger.exception(
                "Data wrangling pipeline failed."
            )
        else:
            logging.exception(
                "Data wrangling pipeline failed."
            )

        return 1

    finally:

        if engine is not None:
            engine.dispose()

            if "logger" in locals():
                logger.info("Database connection closed.")


# STEP 17: Run the main function.

if __name__ == "__main__":
    sys.exit(main())


#########################################################################
# END OF SCRIPT
#########################################################################
