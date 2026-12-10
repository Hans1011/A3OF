"""Mass-balanced aqueous recipe planning; no hardware or third-party imports.

SCW is a mass fraction (0.0002 = 0.02 wt%). Ion is wt% (1 = 1 wt%).
Prepared-phase targets exclude the subsequently added MNP suspension.
Oil-phase preparation is not handled by this module.
"""
import math
import re


def plan_aqueous(surfactant, scw, ion_wt_pct, densities,
                 target_volume_ul=100.0, min_transfer_ul=1.0,
                 max_batch_ul=300.0):
    if surfactant not in ("LDEA", "ODEA", "CDEA"):
        raise ValueError("Unknown aqueous surfactant")
    scw, ion_wt_pct = float(scw), float(ion_wt_pct)
    if not math.isfinite(scw) or not math.isfinite(ion_wt_pct):
        raise ValueError("Concentrations must be finite")
    if not 0 <= scw <= 0.01 or not 0 <= ion_wt_pct <= 10:
        raise ValueError("Target exceeds stock concentration or is negative")
    # Required fractions of the FINAL MASS supplied by each stock.
    fractions = {surfactant: scw / 0.01, "NaCl": (ion_wt_pct / 100) / 0.10}
    water_fraction = 1.0 - sum(fractions.values())
    if water_fraction < -1e-12:
        raise ValueError(
            "Infeasible with 1 wt% surfactant and 10 wt% NaCl stocks: "
            f"required stock mass fractions sum to {sum(fractions.values()):.6g} > 1. "
            "Use independently validated stronger stocks; do not label this as zero reward."
        )
    fractions["water"] = max(0.0, water_fraction)
    rho = {}
    for key, fraction in fractions.items():
        if fraction == 0:
            continue
        value = densities.get(key)
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"Missing/invalid measured density for {key} (g/mL)")
        rho[key] = float(value)
    if not (0 < min_transfer_ul <= 20 and 20 <= target_volume_ul <= max_batch_ul):
        raise ValueError("Invalid batch volume or P20 transfer limits")
    mass_mg = target_volume_ul / sum(fractions[k] / rho[k] for k in rho)
    volumes = {k: mass_mg * fractions[k] / rho[k] for k in rho}
    # Increase batch size rather than rounding a small transfer up.
    scale = max(1.0, min_transfer_ul / min(volumes.values()))
    if sum(volumes.values()) * scale > max_batch_ul + 1e-9:
        raise ValueError("Transfer too small for configured pipette; validated working stock needed")
    volumes = {k: round(v * scale, 6) for k, v in volumes.items()}
    delivered_mass = sum(volumes[k] * rho[k] for k in volumes)
    actual_scw = volumes.get(surfactant, 0) * rho.get(surfactant, 0) * 0.01 / delivered_mass
    actual_salt = volumes.get("NaCl", 0) * rho.get("NaCl", 0) * 0.10 / delivered_mass
    if abs(actual_scw - scw) > 1e-8 or abs(actual_salt - ion_wt_pct / 100) > 1e-8:
        raise ValueError("Command rounding exceeds mass-fraction tolerance")
    return {
        "surfactant": surfactant, "target_scw_mass_fraction": scw,
        "target_NaCl_wt_pct": ion_wt_pct, "volumes_ul": volumes,
        "densities_g_ml": rho, "total_mass_mg": delivered_mass,
        "actual_scw_mass_fraction": actual_scw,
        "actual_NaCl_wt_pct": actual_salt * 100,
        "basis": "prepared aqueous phase before MNP addition",
    }


def split_transfer(volume_ul, max_ul=20.0, min_ul=1.0):
    """Equal aliquots avoid a sub-minimum last aliquot on the P20."""
    if not math.isfinite(volume_ul) or volume_ul < min_ul:
        raise ValueError("Invalid/too-small transfer")
    count = math.ceil(volume_ul / max_ul)
    aliquot = volume_ul / count
    if aliquot < min_ul:
        raise ValueError("Aliquot is below the validated minimum")
    return [aliquot] * count


def plan_oil(oil, surfactant, sco, stock, pure_density,
             target_volume_ul=100.0, min_transfer_ul=1.0, max_batch_ul=300.0):
    sco = float(sco)
    if not math.isfinite(sco) or not 0 <= sco <= 1:
        raise ValueError("Invalid oil surfactant mass fraction")
    if sco == 0:
        return None  # Use the pure oil directly; no stock is consumed or screened.
    stock_pct = stock.get("stock_wt_pct")
    if stock_pct is None or not math.isfinite(float(stock_pct)) or not 0 < stock_pct <= 100:
        raise ValueError(f"Fill oil stock wt% for {oil}/{surfactant}")
    if stock_pct != 100 and stock.get("carrier_oil") != oil:
        raise ValueError("Oil stock carrier must match target oil")
    fraction = sco / (stock_pct / 100)
    if fraction > 1 + 1e-12:
        raise ValueError("Oil target exceeds stock concentration")
    fraction = min(1.0, fraction)
    parts = {"stock": fraction, "oil": 1 - fraction}
    densities = {"stock": stock.get("rho_stock"), "oil": pure_density}
    for k, f in parts.items():
        if f > 0 and (densities[k] is None or not math.isfinite(float(densities[k])) or densities[k] <= 0):
            raise ValueError(f"Fill positive measured density: {oil}/{surfactant}/{k}")
    mass = target_volume_ul / sum(f / densities[k] for k, f in parts.items() if f > 0)
    v = {k: mass*f/densities[k] for k, f in parts.items() if f > 0}
    scale = max(1.0, min_transfer_ul / min(v.values()))
    if sum(v.values()) * scale > max_batch_ul:
        raise ValueError("Oil stock requires a validated working dilution or larger vessel")
    v = {k: round(x*scale, 6) for k, x in v.items()}
    actual_mass = sum(v[k]*densities[k] for k in v)
    actual_sco = v['stock']*densities['stock']*(stock_pct/100)/actual_mass
    if abs(actual_sco-sco) > 1e-8:
        raise ValueError("Oil command rounding exceeds mass-fraction tolerance")
    return {"oil": oil, "surfactant": surfactant, "target_sco_mass_fraction": sco,
            "stock_wt_pct": stock_pct, "carrier_oil": stock.get('carrier_oil'),
            "densities_g_ml": densities, "volumes_ul": v,
            "total_mass_mg": actual_mass, "actual_sco_mass_fraction": actual_sco}


def build_oil_command(plan, target, stock_well, pure_oil_well):
    if any(re.fullmatch(r"[A-H](?:[1-9]|1[0-2])", w or '') is None
           for w in (target, stock_well, pure_oil_well)):
        raise ValueError("Invalid oil source/target well")
    if len({target, stock_well, pure_oil_well}) != 3:
        raise ValueError("Oil source and target wells must differ")
    v = plan['volumes_ul']
    return f"mix|{target}|{stock_well}|{v['stock']:.6f}|{pure_oil_well}|{v.get('oil',0):.6f}"


def build_command(plan, target, surf_well, salt_well, water_well):
    wells = (target, surf_well, salt_well, water_well)
    if any(re.fullmatch(r"[A-H](?:[1-9]|1[0-2])", w) is None for w in wells):
        raise ValueError("Invalid plate well")
    if len(set(wells)) != 4:
        raise ValueError("Source and target wells must be distinct")
    v = plan["volumes_ul"]
    command = (f"aq|{target}|{surf_well}|{v.get(plan['surfactant'], 0):.6f}|"
               f"{salt_well}|{v.get('NaCl', 0):.6f}|{water_well}|{v.get('water', 0):.6f}")
    if len(command.encode("ascii")) >= 100:
        raise ValueError("Command exceeds ESP32 payload")
    return command
