"""Import-safe functions extracted verbatim from the historical oil bridge."""
from pathlib import Path
import numpy as np
import pandas as pd

def _load_oil_descriptor_context(descriptor_path: Path) -> str:
    if not descriptor_path.exists():
        raise FileNotFoundError(
            f"Oil descriptor table not found: {descriptor_path}. "
            "Please fill or place the descriptor CSV at this path."
        )

    descriptors = pd.read_csv(descriptor_path, dtype=str, keep_default_na=False)
    required = {"oil_type"}
    missing = required.difference(descriptors.columns)
    if missing:
        raise KeyError(
            f"Oil descriptor table is missing required columns: {sorted(missing)}"
        )

    # Keep the table auditable and avoid silently inventing values.
    descriptors = descriptors.copy()
    descriptors["oil_type"] = descriptors["oil_type"].astype(str).str.strip()
    descriptors = descriptors[descriptors["oil_type"].ne("")]
    if descriptors.empty:
        raise ValueError("Oil descriptor table contains no non-empty oil_type rows.")

    context_columns = [
        "oil_type",
        "viscosity_cSt",
        "viscosity_temperature_C",
        "relative_permittivity",
        "permittivity_temperature_C",
        "oil_air_surface_tension_mN_m",
        "surface_tension_temperature_C",
        "source_reference",
        "notes",
    ]
    context_columns = [c for c in context_columns if c in descriptors.columns]
    rows = []
    for _, row in descriptors[context_columns].iterrows():
        fields = []
        for col in context_columns:
            value = str(row[col]).strip()
            if value:
                fields.append(f"{col}={value}")
            else:
                fields.append(f"{col}=not provided")
        rows.append("- " + "; ".join(fields))

    return "\n".join(rows)

def _build_oil_property_evidence(
    experiment_df: pd.DataFrame,
    descriptor_path: Path,
) -> str:
    """Build data-derived oil-property evidence for the final LLM.

    This is deliberately computed from the measured data and descriptor table.
    No direction (for example, "low viscosity is favorable") is written into
    the prompt in advance.  The LLM receives the oil-level reward summaries,
    descriptor values, rank correlations, and median-split comparisons and
    must infer only the patterns supported by these numbers.
    """
    descriptors = pd.read_csv(descriptor_path, dtype=str, keep_default_na=False)
    descriptors["oil_type"] = descriptors["oil_type"].astype(str).str.strip()

    required = {"oil_type", "viscosity_cSt", "relative_permittivity",
                "oil_air_surface_tension_mN_m"}
    missing = required.difference(descriptors.columns)
    if missing:
        raise KeyError(
            f"Oil descriptor table is missing required columns for analysis: {sorted(missing)}"
        )

    df = experiment_df.copy()
    df["oil_type"] = df["oil_type"].astype(str).str.strip()
    df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
    if "predicted_reward" in df.columns:
        df["predicted_reward"] = pd.to_numeric(df["predicted_reward"], errors="coerce")
    else:
        df["predicted_reward"] = np.nan

    # Summarise the measured and full-data-model reward at the oil level.
    grouped = (
        df.groupby("oil_type", dropna=False)
        .agg(
            n_records=("reward", "size"),
            observed_reward_mean=("reward", "mean"),
            observed_reward_sd=("reward", "std"),
            predicted_reward_mean=("predicted_reward", "mean"),
        )
        .reset_index()
    )
    merged = grouped.merge(
        descriptors[
            [
                "oil_type",
                "viscosity_cSt",
                "relative_permittivity",
                "oil_air_surface_tension_mN_m",
            ]
        ],
        on="oil_type",
        how="left",
        validate="one_to_one",
    )

    numeric_props = [
        ("viscosity_cSt", "viscosity"),
        ("relative_permittivity", "relative_permittivity"),
        ("oil_air_surface_tension_mN_m", "oil_air_surface_tension"),
    ]
    lines = [
        "--- Data-derived oil-property evidence (computed, not prespecified) ---",
        "The following summaries are descriptive associations across the tested oil identities.",
        "They do not establish causality, and descriptor values may be confounded with chemical class.",
        "The surface-tension column is oil-air surface tension when labelled as such; it is not automatically oil-water interfacial tension.",
        "",
        "Oil-level table:",
    ]

    for _, row in merged.sort_values("observed_reward_mean", ascending=False).iterrows():
        def _fmt(value, digits=4):
            return "NA" if pd.isna(value) else f"{float(value):.{digits}g}"

        lines.append(
            "- oil={oil}; n={n}; observed_reward_mean={obs}; observed_reward_sd={sd}; "
            "predicted_reward_mean={pred}; viscosity_cSt={vis}; relative_permittivity={eps}; "
            "oil_air_surface_tension_mN_m={gamma}".format(
                oil=row["oil_type"],
                n=int(row["n_records"]),
                obs=_fmt(row["observed_reward_mean"]),
                sd=_fmt(row["observed_reward_sd"]),
                pred=_fmt(row["predicted_reward_mean"]),
                vis=_fmt(row["viscosity_cSt"]),
                eps=_fmt(row["relative_permittivity"]),
                gamma=_fmt(row["oil_air_surface_tension_mN_m"]),
            )
        )

    lines.extend(["", "Descriptor-level comparisons across oils with non-missing values:"])
    for column, label in numeric_props:
        sub = merged.copy()
        sub[column] = pd.to_numeric(sub[column], errors="coerce")
        sub = sub.dropna(subset=[column, "observed_reward_mean"])
        if len(sub) < 3 or sub[column].nunique() < 2:
            lines.append(f"- {label}: insufficient oil-level data for comparison (n={len(sub)}).")
            continue

        rho_obs = sub[column].corr(sub["observed_reward_mean"], method="spearman")
        rho_pred = sub[column].corr(sub["predicted_reward_mean"], method="spearman")
        cutoff = sub[column].median()
        low = sub[sub[column] <= cutoff]["observed_reward_mean"]
        high = sub[sub[column] > cutoff]["observed_reward_mean"]
        lines.append(
            f"- {label}: n_oils={len(sub)}; descriptor_min={sub[column].min():.6g}; "
            f"descriptor_median={cutoff:.6g}; descriptor_max={sub[column].max():.6g}; "
            f"Spearman_rho_with_observed_reward={rho_obs:.4f}; "
            f"Spearman_rho_with_predicted_reward={rho_pred:.4f}; "
            f"observed_reward_mean_low_group={low.mean():.4f}; "
            f"observed_reward_mean_high_group={high.mean():.4f}; "
            f"low_group_n={len(low)}; high_group_n={len(high)}"
        )

        # Sorted pairs make non-monotonicity visible to the model without
        # prescribing a verbal interpretation.
        pairs = "; ".join(
            f"{r.oil_type}:({float(getattr(r, column)):.6g},{float(r.observed_reward_mean):.4f})"
            for r in sub.sort_values(column).itertuples()
        )
        lines.append(
            f"  sorted_pairs_{label}=[descriptor_value, observed_reward_mean]: {pairs}"
        )

    return "\n".join(lines)
