import pandas as pd


def detect_feature_columns(df: pd.DataFrame, target_col: str | None = None) -> tuple[list[str], list[str]]:
    features = df.drop(columns=[target_col], errors="ignore") if target_col else df.copy()
    num_cols = features.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = features.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    return num_cols, cat_cols


def validate_required_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"ستون‌های زیر در دیتای ورودی پیدا نشدند: {missing}")