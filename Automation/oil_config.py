"""Oil stocks: fill measured values before running the corresponding recipe.

rho_oil: pure oil density in g/mL.
stock_wt_pct: active surfactant wt% in its stock (not a dilution factor).
rho_stock: stock density in g/mL.
carrier_oil must equal the target oil, unless stock_wt_pct is 100 (neat).
well must identify an actually loaded stock; it cannot be shared between
different simultaneously loaded liquids. Plate 6 A6:H12 is reserved for mixing.
"""
OILS = ["PMX-10", "PMX-20", "PMX-50", "PMX-100", "PMX-200",
        "PMX-500", "PMX-1000", "PMX-30000", "PMX-60000",
        "7500", "FC-40", "PFPE", "mineral", "PMX-350"]
SURFACTANTS = ["AEO-5", "Pico-surf", "Perfluoro", "TEGO-410"]
rho_oil = {oil: None for oil in OILS}
# Fill only the oil/surfactant combinations that are physically loaded.
# None is deliberate: it blocks an unconfigured experiment.
stocks = {(oil, surf): {"stock_wt_pct": 1.0, "rho_stock": None,
                       "carrier_oil": oil, "well": None}
          for oil in OILS for surf in SURFACTANTS}
