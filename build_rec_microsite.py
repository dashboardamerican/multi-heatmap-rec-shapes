"""Build a single-file HTML microsite explaining volumetric vs vertical REC slicing.

Uses wind as the central example because wind's continuous-but-variable output
makes shape-breaking visually compelling. The weekly view is the single canvas
throughout — successive overlays add: proportional share → load → match →
excess → the sale → the second buyer's wrong assumption → double counting.

Reads zone profiles from normalized_data_2035_by_zone_new.csv, emits rec_shapes.html.
"""
import json
import pandas as pd
import numpy as np

CSV_PATH = "normalized_data_2035_by_zone_new.csv"
ZONE = "California"
OUTPUT = "rec_shapes.html"

WEEK_OF_YEAR = 8   # late February — wind has visible variability that week
DATACENTER_LOAD_MW = 10.0


def load_zone():
    df = pd.read_csv(CSV_PATH)
    ca = df[df.zone == ZONE].reset_index(drop=True).copy()
    assert len(ca) == 8760
    hours_per_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    month_assign = []
    for m, h in enumerate(hours_per_month):
        month_assign += [m] * (h * 24)
    ca["month"] = month_assign[:8760]
    return ca


def round_list(arr, decimals=3):
    return [round(float(x), decimals) for x in arr]


def main():
    ca = load_zone()
    wind = ca.normalized_wind.to_numpy()
    months = ca.month.to_numpy()

    WIND_FACILITY_MW = 100.0
    wind_gen = wind * WIND_FACILITY_MW
    wind_annual_mwh = float(wind_gen.sum())

    load = np.full(8760, DATACENTER_LOAD_MW)
    load_annual_mwh = float(load.sum())

    # Buyer purchases 87,600 MWh of wind RECs (100% annual volumetric)
    BUYER_PURCHASE_MWH = load_annual_mwh
    buyer_frac = BUYER_PURCHASE_MWH / wind_annual_mwh
    buyer_share = wind_gen * buyer_frac      # proportional share per hour

    # PROPORTIONAL match
    matched_proportional = np.minimum(buyer_share, load)
    excess_proportional = np.maximum(0.0, buyer_share - load)   # per-hour surplus
    gap_proportional = np.maximum(0.0, load - buyer_share)

    matched_proportional_total = float(matched_proportional.sum())
    excess_proportional_total = float(excess_proportional.sum())
    hourly_match_proportional_pct = matched_proportional_total / load_annual_mwh * 100

    # VERTICAL: buyer sells off the excess (max(0, share - load))
    # Buyer retains: K = min(share, load) per hour
    retained = np.minimum(buyer_share, load)
    sold_excess = np.maximum(0.0, buyer_share - load)
    retained_total = float(retained.sum())
    sold_excess_total = float(sold_excess.sum())

    # Buyer #2 buys sold_excess_total MWh as "normal volumetric RECs"
    # Under the default proportional reading, buyer #2 assumes a shape =
    # (sold_excess_total / wind_annual_mwh) * wind_gen per hour.
    buyer2_frac = sold_excess_total / wind_annual_mwh
    buyer2_assumed_shape = wind_gen * buyer2_frac

    # DOUBLE-COUNTING: every MWh that buyer #2 ASSUMES they own is overlap
    # with buyer #1's retained band, because buyer #2's assumed shape never
    # exceeds buyer #1's retained at any hour.
    overlap_dbl = np.minimum(buyer2_assumed_shape, retained)
    overlap_total = float(overlap_dbl.sum())
    overlap_share_of_buyer2 = overlap_total / sold_excess_total * 100

    # =============== TWO EQUAL BUYERS for the cherry-pick comparison ===============
    # Two buyers, each with 10 MW load, each purchased 43,800 MWh of wind RECs
    # (50% annual volumetric coverage). Combined: 87,600 MWh = 29.3% of facility
    # (same combined pool as buyer #1's original purchase above).
    #
    # Under "both proportional": each owns 14.65% of every hour → moderate score
    # Under "vertical cherry-pick": B1 takes the load-band (more than their fair
    #     half), B2 is left with the residual peaks. Scores diverge symmetrically.
    EQUAL_BUYER_PURCHASE = BUYER_PURCHASE_MWH / 2.0   # 43,800 MWh each
    equal_buyer_load_mw = DATACENTER_LOAD_MW           # 10 MW (same as buyer #1)
    equal_buyer_load = np.full(8760, equal_buyer_load_mw)
    equal_buyer_load_annual = float(equal_buyer_load.sum())

    # Each buyer's PROPORTIONAL share (state 1 = both proportional baseline)
    equal_buyer_frac = EQUAL_BUYER_PURCHASE / wind_annual_mwh  # ~14.65%
    equal_buyer_prop_shape = wind_gen * equal_buyer_frac
    equal_buyer_prop_matched = np.minimum(equal_buyer_prop_shape, equal_buyer_load)
    equal_buyer_prop_hourly_pct = equal_buyer_prop_matched.sum() / equal_buyer_load_annual * 100

    # CHERRY-PICK (state 2 = vertical, both honest):
    #   - Buyer #1 takes the COMBINED load-band of the 29.3% pool (65,042 MWh)
    #   - Buyer #2 is left with the COMBINED residual peaks (22,558 MWh)
    # Under this asymmetric ownership change, B1 gained MWh from B2.
    b1_cherry_shape = retained   # load-band of combined 29.3% pool
    b1_cherry_matched = np.minimum(b1_cherry_shape, equal_buyer_load)  # = retained itself
    b1_cherry_hourly_pct = b1_cherry_matched.sum() / equal_buyer_load_annual * 100  # = 74.2%

    b2_cherry_shape = sold_excess   # residual peaks (max(0, 0.293*wind - 10))
    b2_cherry_matched = np.minimum(b2_cherry_shape, equal_buyer_load)
    b2_cherry_hourly_pct = b2_cherry_matched.sum() / equal_buyer_load_annual * 100  # ~25%

    # STATE 3 (vertical, but B2 defaults to original proportional reading):
    # B2 still physically owns the residual peaks but reports their score using
    # their ORIGINAL proportional shape (state 1's shape). Over-claim = what
    # they claim minus what they physically deliver.
    b2_default_claimed_matched = equal_buyer_prop_matched.sum()
    b2_default_actual_matched = b2_cherry_matched.sum()
    b2_default_overclaim_mwh = float(b2_default_claimed_matched - b2_default_actual_matched)
    b2_default_overclaim_pp = (b2_default_claimed_matched - b2_default_actual_matched) / equal_buyer_load_annual * 100

    # Keep the legacy buyer2 variables for now (used by the existing sale chart
    # before Figure 5 — Figure 4 still shows the partition narrative).
    BUYER2_LOAD_MW = equal_buyer_load_mw
    buyer2_load = equal_buyer_load
    buyer2_load_annual_mwh = equal_buyer_load_annual
    buyer2_matched_proportional = equal_buyer_prop_matched
    buyer2_hourly_match_proportional = equal_buyer_prop_hourly_pct
    actual_residual = sold_excess
    buyer2_matched_residual = b2_cherry_matched
    buyer2_hourly_match_residual = b2_cherry_hourly_pct
    buyer2_overclaim_mwh = b2_default_overclaim_mwh

    # WEEKLY slice
    wk_start = WEEK_OF_YEAR * 168
    wk_end = wk_start + 168
    wk_hours = list(range(168))

    wk = {
        "hours": wk_hours,
        "wind_facility_mw": round_list(wind_gen[wk_start:wk_end]),
        "buyer_share_mw": round_list(buyer_share[wk_start:wk_end]),
        "load_mw": round_list(load[wk_start:wk_end]),
        "matched_mw": round_list(matched_proportional[wk_start:wk_end]),
        "gap_mw": round_list(gap_proportional[wk_start:wk_end]),
        "excess_mw": round_list(excess_proportional[wk_start:wk_end]),
        "retained_mw": round_list(retained[wk_start:wk_end]),
        "sold_excess_mw": round_list(sold_excess[wk_start:wk_end]),
        "buyer2_assumed_mw": round_list(buyer2_assumed_shape[wk_start:wk_end]),
        "overlap_mw": round_list(overlap_dbl[wk_start:wk_end]),
        "buyer2_load_mw": round_list(buyer2_load[wk_start:wk_end]),
        "buyer2_matched_proportional_mw": round_list(buyer2_matched_proportional[wk_start:wk_end]),
        "buyer2_matched_residual_mw": round_list(buyer2_matched_residual[wk_start:wk_end]),
        # Equal-buyer comparison: each buyer's proportional shape (14.65% of facility)
        "equal_buyer_prop_shape_mw": round_list(equal_buyer_prop_shape[wk_start:wk_end]),
        "equal_buyer_prop_matched_mw": round_list(equal_buyer_prop_matched[wk_start:wk_end]),
    }

    monthly_wind = [float(wind_gen[months == m].sum()) for m in range(12)]
    monthly_share = [x / wind_annual_mwh * 100 for x in monthly_wind]

    # ============= MONTHLY SECTION SCENARIO =============
    # Realistic scenario: a buyer with a 10 MW datacenter (87,600 MWh/yr load)
    # signs a contract for 22,558 MWh of wind RECs that came from the May
    # batch. They're under-procured (25.7% annual volumetric), which is
    # typical for corporate procurement.
    #
    # The chart shows the facility's annual profile (monthly production)
    # with the buyer's claim highlighted. Two interpretations:
    #   (A) Volumetric REC, May batch -> applies proportionally across year
    #   (B) "May REC" -> applies vertically, May only
    #
    # We also model what happens to OTHER volumetric buyers (the ripple):
    # if any portion of May is claimed monthly, volumetric peers lose that
    # portion of May from their proportional shape — "proportional minus May".
    MAY_MONTH_IDX = 4
    may_production_mwh = monthly_wind[MAY_MONTH_IDX]
    monthly_buyer_purchase_mwh = sold_excess_total   # 22,558 MWh
    monthly_buyer_load_mw = 10.0                     # 10 MW realistic datacenter
    monthly_buyer_load = np.full(8760, monthly_buyer_load_mw)
    monthly_buyer_load_annual = float(monthly_buyer_load.sum())

    # Interpretation A: volumetric (proportional across the year)
    vol_frac = monthly_buyer_purchase_mwh / wind_annual_mwh
    shape_volumetric = wind_gen * vol_frac
    matched_volumetric = np.minimum(shape_volumetric, monthly_buyer_load)
    hourly_match_volumetric_pct = matched_volumetric.sum() / monthly_buyer_load_annual * 100

    # Interpretation B: monthly REC (only May hours)
    may_frac = monthly_buyer_purchase_mwh / may_production_mwh
    shape_monthly_only = np.where(months == MAY_MONTH_IDX, wind_gen * may_frac, 0.0)
    matched_monthly_only = np.minimum(shape_monthly_only, monthly_buyer_load)
    hourly_match_monthly_pct = matched_monthly_only.sum() / monthly_buyer_load_annual * 100

    # RIPPLE: what a typical VOLUMETRIC PEER loses when May is monthly-claimed.
    # The peer holds 22,558 MWh of volumetric wind RECs (same size as our buyer
    # for comparison). Under the default, their proportional shape spans the
    # whole year. After May is vertically claimed by someone else, May is
    # removed from their proportional pool.
    peer_load_mw = monthly_buyer_load_mw
    peer_load = monthly_buyer_load
    peer_shape_pristine = wind_gen * vol_frac
    peer_matched_pristine = np.minimum(peer_shape_pristine, peer_load)
    peer_hourly_match_pristine = peer_matched_pristine.sum() / monthly_buyer_load_annual * 100

    peer_shape_after = np.where(months == MAY_MONTH_IDX, 0.0, peer_shape_pristine)
    peer_matched_after = np.minimum(peer_shape_after, peer_load)
    peer_hourly_match_after = peer_matched_after.sum() / monthly_buyer_load_annual * 100

    peer_drop_pts = peer_hourly_match_pristine - peer_hourly_match_after

    # Year-long daily aggregates of the peer's matched MWh — for the line chart
    days = np.repeat(np.arange(365), 24)
    peer_matched_daily_pristine = np.array(
        [float(peer_matched_pristine[days == d].sum()) for d in range(365)]
    )
    peer_matched_daily_after = np.array(
        [float(peer_matched_after[days == d].sum()) for d in range(365)]
    )
    # Day-of-year range for May (May 1 = day 120; 31 days)
    may_day_start = 120
    may_day_end = 151  # exclusive

    # Per-month aggregates for the bar chart
    hours_per_month_arr = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    monthly_load_mwh_arr = [monthly_buyer_load_mw * h * 24 for h in hours_per_month_arr]
    monthly_facility_mwh_arr = monthly_wind   # facility's own monthly production
    monthly_matched_volumetric_arr = [float(matched_volumetric[months == m].sum()) for m in range(12)]
    monthly_matched_monthly_arr = [float(matched_monthly_only[months == m].sum()) for m in range(12)]
    monthly_shape_volumetric_arr = [float(shape_volumetric[months == m].sum()) for m in range(12)]
    monthly_shape_monthly_arr = [float(shape_monthly_only[months == m].sum()) for m in range(12)]
    # Peer monthly matched (proportional vs proportional-minus-May)
    monthly_peer_matched_pristine = [float(peer_matched_pristine[months == m].sum()) for m in range(12)]
    monthly_peer_matched_after = [float(peer_matched_after[months == m].sum()) for m in range(12)]

    payload = {
        "facility": {
            "wind_mw": WIND_FACILITY_MW,
            "wind_annual_mwh": wind_annual_mwh,
        },
        "buyer": {
            "load_mw": DATACENTER_LOAD_MW,
            "load_annual_mwh": load_annual_mwh,
            "purchase_mwh": BUYER_PURCHASE_MWH,
            "fraction_pct": buyer_frac * 100,
            "annual_volumetric_match_pct": BUYER_PURCHASE_MWH / load_annual_mwh * 100,
            "hourly_match_proportional_pct": hourly_match_proportional_pct,
            "matched_mwh": matched_proportional_total,
            "excess_mwh": excess_proportional_total,
        },
        "vertical": {
            "retained_mwh": retained_total,
            "sold_excess_mwh": sold_excess_total,
            "sold_share_of_purchase_pct": sold_excess_total / BUYER_PURCHASE_MWH * 100,
            "buyer2_frac_pct": buyer2_frac * 100,
            "overlap_mwh": overlap_total,
            "overlap_share_of_buyer2_pct": overlap_share_of_buyer2,
            "buyer2_hourly_match_proportional_pct": float(buyer2_hourly_match_proportional),
            "buyer2_hourly_match_residual_pct": float(buyer2_hourly_match_residual),
            "buyer2_overclaim_mwh": buyer2_overclaim_mwh,
            # Equal-buyer comparison fields (new)
            "equal_buyer_purchase_mwh": float(EQUAL_BUYER_PURCHASE),
            "equal_buyer_frac_pct": float(equal_buyer_frac * 100),
            "equal_buyer_prop_hourly_pct": float(equal_buyer_prop_hourly_pct),
            "b1_cherry_hourly_pct": float(b1_cherry_hourly_pct),
            "b2_cherry_hourly_pct": float(b2_cherry_hourly_pct),
            "b2_default_overclaim_mwh": float(b2_default_overclaim_mwh),
            "b2_default_overclaim_pp": float(b2_default_overclaim_pp),
        },
        "week": wk,
        "week_label": f"week {WEEK_OF_YEAR + 1} (late February)",
        "monthly": {
            "labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            "wind_share_pct": [round(x, 1) for x in monthly_share],
            "facility_mwh": [round(x, 0) for x in monthly_facility_mwh_arr],
            "load_mwh": [round(x, 1) for x in monthly_load_mwh_arr],
            "matched_volumetric_mwh": [round(x, 1) for x in monthly_matched_volumetric_arr],
            "matched_monthly_mwh": [round(x, 1) for x in monthly_matched_monthly_arr],
            "shape_volumetric_mwh": [round(x, 1) for x in monthly_shape_volumetric_arr],
            "shape_monthly_mwh": [round(x, 1) for x in monthly_shape_monthly_arr],
            "peer_matched_pristine_mwh": [round(x, 1) for x in monthly_peer_matched_pristine],
            "peer_matched_after_mwh": [round(x, 1) for x in monthly_peer_matched_after],
            "peer_daily_pristine_mwh": [round(float(x), 1) for x in peer_matched_daily_pristine],
            "peer_daily_after_mwh": [round(float(x), 1) for x in peer_matched_daily_after],
            "may_day_start": may_day_start,
            "may_day_end": may_day_end,
            "hourly_match_volumetric_pct": float(hourly_match_volumetric_pct),
            "hourly_match_monthly_pct": float(hourly_match_monthly_pct),
            "peer_hourly_match_pristine_pct": float(peer_hourly_match_pristine),
            "peer_hourly_match_after_pct": float(peer_hourly_match_after),
            "peer_drop_pts": float(peer_drop_pts),
            "buyer_load_mw": monthly_buyer_load_mw,
            "buyer_purchase_mwh": monthly_buyer_purchase_mwh,
            "buyer_annual_volumetric_pct": monthly_buyer_purchase_mwh / monthly_buyer_load_annual * 100,
            "may_frac_pct": may_frac * 100,
            "vol_frac_pct": vol_frac * 100,
        },
    }

    html = TEMPLATE.replace("__DATA_JSON__", json.dumps(payload, separators=(",", ":")))
    with open(OUTPUT, "w") as f:
        f.write(html)
    print(f"wrote {OUTPUT} ({len(html)/1024:.1f} KB)")
    print(f"  buyer share of facility: {buyer_frac*100:.1f}%")
    print(f"  hourly match (proportional): {hourly_match_proportional_pct:.1f}%")
    print(f"  matched MWh: {matched_proportional_total:,.0f}")
    print(f"  excess MWh (buyer wants to sell): {excess_proportional_total:,.0f}")
    print(f"  buyer #2 frac of facility (assumed): {buyer2_frac*100:.2f}%")
    print(f"  overlap MWh (double-counted): {overlap_total:,.0f}")
    print(f"  overlap as share of buyer #2's claim: {overlap_share_of_buyer2:.1f}%")
    print(f"  buyer #2 hourly match (proportional): {buyer2_hourly_match_proportional:.1f}%")
    print(f"  buyer #2 hourly match (residual): {buyer2_hourly_match_residual:.1f}%")
    print(f"  buyer #2 overclaim under proportional: {buyer2_overclaim_mwh:,.0f} MWh")
    print(f"  monthly buyer hourly (volumetric):  {hourly_match_volumetric_pct:.1f}%")
    print(f"  monthly buyer hourly (monthly REC): {hourly_match_monthly_pct:.1f}%")
    print(f"  peer hourly (pristine):  {peer_hourly_match_pristine:.1f}%")
    print(f"  peer hourly (May removed): {peer_hourly_match_after:.1f}%")
    print(f"  peer drop: {peer_drop_pts:.1f} pts")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Volumetric RECs Are Already Hourly</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {
    --ink: #1a1a1a;
    --ink-soft: #444;
    --ink-faint: #777;
    --rule: #e6e2d9;
    --bg: #fbfaf6;
    --panel: #ffffff;
    --wind: #3b8aa8;
    --wind-soft: #b4d4df;
    --wind-faint: rgba(59,138,168,0.20);
    --load: #2b2b2b;
    --match: #5a9d6a;
    --gap: #c25450;
    --warn: #b03a2e;
    --warn-soft: rgba(176,58,46,0.45);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: Georgia, "Source Serif Pro", "Iowan Old Style", serif;
    font-size: 18px;
    line-height: 1.6;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 0 24px; }
  .narrow { max-width: 720px; margin-left: auto; margin-right: auto; }
  .hero { padding: 96px 24px 48px; border-bottom: 1px solid var(--rule); }
  .hero .eyebrow {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 12px; letter-spacing: 0.18em; text-transform: uppercase;
    color: var(--ink-faint); margin-bottom: 18px;
  }
  h1 {
    font-size: 54px; line-height: 1.08; font-weight: 400;
    margin: 0 0 22px; letter-spacing: -0.01em;
  }
  h1 em { font-style: italic; color: var(--wind); font-weight: 400; }
  .hero .deck {
    font-size: 22px; line-height: 1.45; color: var(--ink-soft);
    max-width: 760px; font-style: italic;
  }
  .hero .byline {
    margin-top: 36px; font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 13px; letter-spacing: 0.06em; color: var(--ink-faint);
  }
  section { padding: 56px 0; border-bottom: 1px solid var(--rule); }
  section h2 {
    font-size: 32px; line-height: 1.2; font-weight: 400;
    margin: 0 0 12px; letter-spacing: -0.005em;
  }
  section h3 {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 12px; letter-spacing: 0.18em; text-transform: uppercase;
    color: var(--wind); font-weight: 600; margin: 0 0 14px;
  }
  section.vertical h3 { color: var(--warn); }
  section.monthly h3 { color: var(--ink-soft); }
  section p { margin: 0 0 18px; }
  section p.lead { font-size: 21px; line-height: 1.5; color: var(--ink); }
  section p.note {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 14px; line-height: 1.55; color: var(--ink-faint);
    border-left: 2px solid var(--rule); padding-left: 14px; margin: 24px 0;
  }
  .chart {
    margin: 32px 0; background: var(--panel);
    border: 1px solid var(--rule); padding: 22px 18px 14px;
    border-radius: 2px;
  }
  .chart .cap {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 12.5px; color: var(--ink-faint);
    margin-top: 10px; line-height: 1.5;
  }
  .chart .cap strong { color: var(--ink); font-weight: 600; }
  .pullquote {
    font-size: 28px; line-height: 1.35; font-style: italic;
    color: var(--ink); border-left: 3px solid var(--wind);
    padding: 4px 0 4px 22px; margin: 36px 0;
  }
  section.vertical .pullquote { border-left-color: var(--warn); }
  .rules {
    background: #fff; border: 1px solid var(--rule);
    padding: 28px 30px; margin: 36px 0;
  }
  .rules ol { margin: 0; padding-left: 22px; font-size: 19px; line-height: 1.55; }
  .rules li { margin-bottom: 10px; }
  .footer {
    padding: 48px 24px 80px; text-align: center;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 12px; letter-spacing: 0.1em;
    color: var(--ink-faint); text-transform: uppercase;
  }
  .step {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 13px; color: var(--ink-faint);
    letter-spacing: 0.08em; text-transform: uppercase; margin-top: 6px;
  }
  .ledger {
    background: var(--panel); border: 1px solid var(--rule);
    padding: 22px 24px; margin: 28px 0;
    font-family: "Helvetica Neue", Arial, sans-serif;
  }
  .ledger .row {
    display: flex; justify-content: space-between; align-items: baseline;
    padding: 8px 0; border-bottom: 1px dotted var(--rule);
  }
  .ledger .row:last-child { border-bottom: 0; }
  .ledger .row.total { font-weight: 600; }
  .ledger .label { color: var(--ink-soft); font-size: 14px; }
  .ledger .value { font-size: 18px; color: var(--ink); font-variant-numeric: tabular-nums; }
  .ledger .value .unit { font-size: 12px; color: var(--ink-faint); margin-left: 4px; }
  .toggle {
    display: inline-flex;
    border: 1px solid var(--rule);
    border-radius: 4px;
    overflow: hidden;
    margin: 0 0 18px;
    font-family: "Helvetica Neue", Arial, sans-serif;
    background: #fff;
  }
  .toggle-btn {
    border: 0;
    background: #fff;
    padding: 9px 16px;
    font-size: 13px;
    color: var(--ink-soft);
    cursor: pointer;
    border-right: 1px solid var(--rule);
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: inherit;
    transition: background 0.12s ease, color 0.12s ease;
  }
  .toggle-btn:last-child { border-right: 0; }
  .toggle-btn:hover { background: #f5f3ee; }
  .toggle-btn.active {
    background: var(--ink);
    color: #fff;
  }
  .toggle-btn .dot {
    width: 8px; height: 8px; border-radius: 50%;
    display: inline-block;
    background: #ccc;
  }
  .toggle-btn .dot.ok { background: var(--match); }
  .toggle-btn .dot.warn { background: var(--warn); }
  .toggle-btn.active .dot.ok { background: #8dd49b; }
  .toggle-btn.active .dot.warn { background: #ff8378; }
  .score-strip {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 14px;
    margin: 6px 0 22px;
    font-family: "Helvetica Neue", Arial, sans-serif;
  }
  .score-item {
    background: #fbfaf6;
    border: 1px solid var(--rule);
    padding: 14px 16px;
    border-radius: 2px;
  }
  .score-item.warn { border-color: rgba(176,58,46,0.4); }
  .score-label {
    display: block;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-faint);
    margin-bottom: 4px;
  }
  .score-value {
    font-size: 26px;
    font-weight: 400;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }
  .score-item.warn .score-value { color: var(--warn); }
  @media (max-width: 720px) {
    .score-strip { grid-template-columns: 1fr; }
  }
  @media (max-width: 720px) {
    h1 { font-size: 36px; }
    .hero .deck { font-size: 18px; }
    section h2 { font-size: 26px; }
  }
</style>
</head>
<body>

<header class="hero">
  <div class="wrap narrow">
    <div class="eyebrow">REC Accounting · Notes from the field</div>
    <h1>Volumetric RECs are <em>already</em> hourly.</h1>
    <p class="deck">
      Hourly REC matching can run on the volumetric infrastructure that
      already exists. The whole framework comes down to two default
      assumptions in the contract language and access to whichever
      production profile the RECs came from. The accounting only breaks
      when buyers re-shape their RECs along the way.
    </p>
    <div class="byline">A visual walkthrough of California wind, traced through a single week.</div>
  </div>
</header>

<!-- ============== HORIZONTAL ============== -->
<section class="horizontal">
  <div class="wrap narrow">
    <h3>Part 1 &middot; Horizontal</h3>
    <h2>One wind farm, one buyer, one week.</h2>
    <p class="lead">
      Most of what's worth seeing here fits inside a single week. The chart
      below shows one hundred megawatts of California wind for seven days
      in late February, hour by hour. The output ramps up and down across
      the week. It rarely hits zero, and it rarely holds steady for long.
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div id="fig-facility" style="height:340px;"></div>
      <div class="cap">
        <strong>Figure 1.</strong> Wind facility output across one week, in
        MW. Annual total comes to about
        <span id="annual-total">~298,580&nbsp;MWh</span>.
      </div>
    </div>
  </div>

  <div class="wrap narrow">
    <p class="step">Step 1 &middot; A volumetric purchase, proportional by default</p>
    <p class="lead">
      A buyer with a 10&nbsp;MW datacenter signs a contract for
      <strong>87,600&nbsp;MWh of volumetric wind RECs</strong>, which works
      out to one year of demand. That's roughly <strong>29%</strong> of the
      facility's annual output. Under the default rule that volumetric RECs
      are proportional, the buyer's hourly share is the facility's shape
      scaled down to that 29% number. The gust pattern and the lull pattern
      come along with it.
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div id="fig-share" style="height:340px;"></div>
      <div class="cap">
        <strong>Figure 2.</strong> The same week. The faded dotted line shows
        the full facility output. The colored bands partition 100% of the
        facility's RECs across three buyers; together, their proportional
        hourly slices add back up to the whole wind shape.
      </div>
    </div>
  </div>

  <div class="wrap narrow">
    <p class="note">
      This is the reason horizontal RECs behave cleanly. The buyers do not
      need to coordinate their hourly profiles with one another; the registry
      sheet only needs to show each buyer's fixed proportional share. If those
      proportional shares add up to the facility's whole output, the hourly
      shapes stack perfectly and there is no hourly double counting. In that
      sense, hourly reporting does not require a new REC instrument. It adds
      generation-profile information to existing volumetric RECs for an
      additional reporting use.
    </p>
    <p class="step">Step 2 &middot; Apply the shape to the load</p>
    <p class="lead">
      Overlay the buyer's share on their flat 10&nbsp;MW load.
      <span style="color:var(--match)">Green</span> shows the hours when the
      buyer's allocated wind actually covers the datacenter.
      <span style="color:var(--gap)">Red</span> shows the hours when the grid
      fills in during lulls. The faint blue above the dashed load line is
      <strong>surplus</strong>, meaning volumetric MWh the buyer technically
      paid for but can't carry forward to the next calm hour.
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div id="fig-match" style="height:380px;"></div>
      <div class="cap">
        <strong>Figure 3.</strong> Annual volumetric match comes in at
        <strong>100%</strong>. Hourly match is
        <strong id="match-pct">—%</strong>. So even after paying for 100% of
        their load, the buyer only physically delivers on
        <span id="match-pct-2">—%</span> of the hours.
      </div>
    </div>
  </div>
</section>

<!-- ============== VERTICAL ============== -->
<section class="vertical">
  <div class="wrap narrow">
    <h3>Part 2 &middot; The temptation</h3>
    <h2>"Just sell the excess."</h2>
    <p class="lead">
      The buyer looks at the same chart and notices a problem. Of the
      87,600&nbsp;MWh they bought, only
      <strong id="kept-mwh">—</strong>&nbsp;MWh sat under their load line and
      contributed to hourly matching. The other
      <strong id="excess-mwh">—</strong>&nbsp;MWh (almost
      <strong id="excess-pct">—%</strong> of the purchase) piled up above the
      load line during gusty hours. From a 24/7 matching perspective, those
      MWh are worth nothing.
    </p>
    <p>
      So they decide to sell off the excess. From the registry's point of
      view nothing has really changed. The paperwork still describes
      volumetric MWh coming from this same wind facility, and a second buyer
      comes along to pay for the surplus.
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div id="fig-sale" style="height:380px;"></div>
      <div class="cap">
        <strong>Figure 4.</strong> Buyer #1 holds onto the
        <span style="color:var(--wind)">blue band</span> beneath the load.
        That's the portion of the shape that did the matching work. The
        <span style="color:var(--warn)">amber peaks</span> are the excess
        being sold to buyer #2. The registry now has two volumetric
        contracts pointed at the same facility, even though the shapes
        underneath are radically different.
      </div>
    </div>
  </div>

  <div class="wrap narrow">
    <p class="step">Step 3 &middot; Score both buyers across three scenarios</p>
    <p class="lead">
      The cleanest way to see the double count is with two equal-sized buyers
      sharing the same pool. Buyer #1 and Buyer #2 both have a 10&nbsp;MW
      datacenter, and each one bought 43,800&nbsp;MWh of wind RECs (half of
      the original 29.3% share). In the baseline scenario where they both
      hold proportional shares, they end up with the same hourly score,
      since they are each proportionally getting half right.
    </p>
    <p>
      Now look at what happens when Buyer #1 cherry-picks the load-band of
      the combined pool, taking more than their fair half. Buyer #2 ends up
      with just the residual peaks. Buyer #1's score climbs, and Buyer #2's
      falls by roughly the same amount. The third scenario uses the same
      vertical split but with Buyer #2 defaulting back to their original
      proportional reading instead of acknowledging the residual. Both
      buyers report the high score, even though the gap between Buyer #2's
      claim and what their physical entitlement actually delivers is the
      double count.
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div class="toggle" role="tablist" aria-label="Two-buyer scenario">
        <button class="toggle-btn active" data-mode="both-proportional" role="tab" aria-selected="true">
          <span class="dot ok"></span> Both proportional
        </button>
        <button class="toggle-btn" data-mode="vertical-honest" role="tab" aria-selected="false">
          <span class="dot ok"></span> Vertical, both honest
        </button>
        <button class="toggle-btn" data-mode="vertical-default" role="tab" aria-selected="false">
          <span class="dot warn"></span> Vertical, buyer #2 defaults
        </button>
      </div>
      <div class="score-strip">
        <div class="score-item">
          <span class="score-label">Buyer #1 score</span>
          <span class="score-value" id="score-buyer1">—%</span>
        </div>
        <div class="score-item">
          <span class="score-label">Buyer #2 score</span>
          <span class="score-value" id="score-buyer2">—%</span>
        </div>
        <div class="score-item warn">
          <span class="score-label">Double-counted</span>
          <span class="score-value" id="score-overclaim">—</span>
        </div>
      </div>
      <div id="fig-double" style="height:560px;"></div>
      <div class="cap" id="fig-double-cap">
        <strong>Figure 5.</strong> <span id="fig-double-cap-text">&mdash;</span>
      </div>
    </div>
  </div>

  <div class="wrap narrow">
    <p class="pullquote">
      The double count is the gap between Buyer #2's claimed score and the
      score their residual shape can physically deliver. It lands in the
      load-band, which is Buyer #1's high-value hours, because that's where
      proportional shapes carry the most matching value.
    </p>
    <p>
      In all three scenarios the buyers are the same, the loads are the
      same, and the total MWh of wind purchased is the same. The only
      variable is how the shape gets partitioned, and whether both buyers
      tell the truth about what they ended up with. When Buyer #2 takes the
      default proportional reading in a vertical world, both buyers walk
      away reporting the high score, but only one of those claims is
      supported by the underlying physics. Buyer #2's extra MWh of "match"
      came out of Buyer #1's load-band.
    </p>
    <p class="note">
      True vertical slicing does have real use cases. Firm wind products
      need it, and so do green tariffs and brokers who slice pools across
      many customers. In every case, the residual shape has to travel with
      the RECs, or the contract has to spell out that the buyer is taking
      a non-proportional slice. Both approaches hold up under audit.
      Accounting breaks down only when someone sells a shape-broken slice
      as a normal volumetric REC and trusts the next buyer to figure out
      the shape on their own.
    </p>
  </div>
</section>

<!-- ============== MONTHLY ============== -->
<section class="monthly">
  <div class="wrap narrow">
    <h3>Part 3 &middot; Monthly</h3>
    <h2>The same problem on a different axis.</h2>
    <p class="lead">
      Wind facilities settle their RECs in monthly batches. January's
      production clears at the end of January, May's clears at the end of
      May, and the same pattern continues through the year. This is just a
      release cadence. The RECs themselves are still <em>volumetric</em>,
      which means they're still proportional across the year, and hourly
      matching keeps working as before.
    </p>
    <p>
      The trouble starts when "the May batch" gets reframed as "a May REC".
      That's the temporal version of vertical shape-breaking. The arithmetic
      runs identically, just on a different axis. It also brings a
      complication the vertical case avoids. A single buyer's monthly
      framing ripples out and degrades the proportional shape for every
      other buyer of the same facility.
    </p>
    <p class="step">Step 4a &middot; The buyer's own score</p>
    <p>
      A 10&nbsp;MW datacenter buyer signs a contract for 22,558&nbsp;MWh of
      wind RECs from the May batch. That covers about 26% of their annual
      load, which is a typical corporate procurement scale. They look at
      the facility's annual production profile and ask the question: what
      shape did I actually buy?
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div class="toggle" role="tablist" aria-label="Monthly batch interpretation">
        <button class="toggle-btn active" data-monthly-mode="volumetric" role="tab" aria-selected="true">
          <span class="dot ok"></span> Volumetric REC, May batch (applies all year)
        </button>
        <button class="toggle-btn" data-monthly-mode="monthly" role="tab" aria-selected="false">
          <span class="dot warn"></span> "May REC" (applies to May only)
        </button>
      </div>
      <div class="score-strip">
        <div class="score-item">
          <span class="score-label">Buyer hourly match</span>
          <span class="score-value" id="mscore-buyer">&mdash;%</span>
        </div>
        <div class="score-item">
          <span class="score-label">vs. volumetric reading</span>
          <span class="score-value" id="mscore-vs">&mdash;</span>
        </div>
        <div class="score-item warn">
          <span class="score-label">Ripple to other buyers</span>
          <span class="score-value" id="mscore-ripple">&mdash;</span>
        </div>
      </div>
      <div id="fig-monthly" style="height:360px;"></div>
      <div class="cap" id="fig-monthly-cap">
        <strong>Figure 6.</strong> <span id="fig-monthly-cap-text">&mdash;</span>
      </div>
    </div>
  </div>

  <div class="wrap narrow">
    <p class="pullquote">
      The MWh count is the same under both readings. So is the facility and
      so is the buyer. The shape interpretation changes the hourly score by
      an order of magnitude. A "May REC" is almost worthless from a 24/7
      matching perspective, since most of it lands above the load line
      during May and spills over as surplus that doesn't carry into June.
    </p>
    <p class="step">Step 4b &middot; The ripple to everyone else</p>
    <p>
      Now consider a different buyer entirely, who we'll call the volumetric
      peer. They never touched the May batch. They bought 22,558&nbsp;MWh of
      generic volumetric wind RECs from the same facility, expecting their
      proportional share of every hour the facility runs. Under the default
      rule, that proportional share includes May.
    </p>
    <p>
      When someone else upstream claims their May batch as a "May REC",
      May's production is no longer in the volumetric pool. The peer's
      proportional shape now has to route around it. May becomes a zero in
      the peer's year, even though they paid for an annual claim that
      should have included it.
    </p>
  </div>

  <div class="wrap">
    <div class="chart">
      <div class="toggle" role="tablist" aria-label="Peer's interpretation after May claim">
        <button class="toggle-btn active" data-ripple-mode="pristine" role="tab" aria-selected="true">
          <span class="dot ok"></span> Pristine pool, no one claimed May
        </button>
        <button class="toggle-btn" data-ripple-mode="honest" role="tab" aria-selected="false">
          <span class="dot ok"></span> May claimed, peer honestly drops May
        </button>
        <button class="toggle-btn" data-ripple-mode="default" role="tab" aria-selected="false">
          <span class="dot warn"></span> May claimed, peer defaults to proportional
        </button>
      </div>
      <div class="score-strip">
        <div class="score-item">
          <span class="score-label">Peer hourly match</span>
          <span class="score-value" id="pscore-buyer">&mdash;%</span>
        </div>
        <div class="score-item">
          <span class="score-label">vs. pristine pool</span>
          <span class="score-value" id="pscore-drop">&mdash;</span>
        </div>
        <div class="score-item warn">
          <span class="score-label">Double-counted with May claimer</span>
          <span class="score-value" id="pscore-double">&mdash;</span>
        </div>
      </div>
      <div id="fig-ripple" style="height:320px;"></div>
      <div class="cap" id="fig-ripple-cap">
        <strong>Figure 7.</strong> <span id="fig-ripple-cap-text">&mdash;</span>
      </div>
    </div>
  </div>

  <div class="wrap narrow">
    <p>
      This is what makes monthly more dangerous than vertical. A vertical
      split only affects the two parties to a specific sale. A monthly
      claim affects every volumetric REC the facility has ever issued,
      across every batch. When one buyer treats one month as theirs and
      theirs alone, they've irreversibly modified what the word "volumetric"
      can mean for every other counterparty, without those counterparties
      ever signing anything.
    </p>
    <p class="pullquote">
      To claim a month outright, you have to own every REC the facility
      will ever issue, indefinitely. Owning just the May batch leaves you
      short. A monthly claim is vertical against the facility's whole
      annual shape, because the moment you carve May out, the rest of the
      year reshapes for every other counterparty.
    </p>
    <p>
      If you don't own all of it, the assumption everyone else makes is
      proportional. That makes you the double-counter for every batch they
      ever bought from this facility. The same rule applies to any specific
      vertical slice: owning the slice cleanly also requires owning the rest
      of the entire facility shape, so the residual cannot be silently
      reassigned under the old proportional default.
    </p>
    <p>
      The fix here lives in the contract terminology. The May batch should
      be called a volumetric REC that happened to be released in May, and
      buyers should apply it across the year. Alternatively, registries can
      state that aggregate volumetric attributes cannot be shape-broken at
      all. Registries and contract templates can stay exactly as they are as
      long as the default contractual reading lands on proportional and any
      non-proportional slice is made explicit.
    </p>
  </div>
</section>

<!-- ============== BOTTOM LINE ============== -->
<section>
  <div class="wrap narrow">
    <h3>Bottom line</h3>
    <h2>The whole framework in two clauses.</h2>
    <div class="rules">
      <ol>
        <li>RECs are <strong>volumetric</strong> unless contractually specified otherwise.</li>
        <li>Volumetric RECs are <strong>proportional</strong> to the source facility's production unless contractually specified otherwise.</li>
      </ol>
    </div>
    <p>
      With those two clauses in any standard REC purchase agreement, hourly
      accounting turns into a downstream computation that runs on
      arithmetic and a production profile. Every existing volumetric
      registry can already serve as a Config&nbsp;3 hourly system once the
      contract language catches up.
    </p>
    <p>
      The harder work happens upstream of any registry. Market participants
      need to settle on a default contractual interpretation, and that
      default has to be proportional. Vertical slicing then becomes the
      explicit exception, and when it comes up, the residual shape has to
      travel with whatever's left.
    </p>
  </div>
</section>

<div class="footer">Notes on REC accounting</div>

<script>
const DATA = __DATA_JSON__;

const C = {
  wind: "#3b8aa8",
  windSoft: "#b4d4df",
  windFaint: "rgba(59,138,168,0.20)",
  windMed: "rgba(59,138,168,0.55)",
  buyer1: "rgba(59,138,168,0.62)",
  buyer2: "rgba(211,156,63,0.62)",
  buyer3: "rgba(125,107,179,0.62)",
  buyerLine: "#1f5f78",
  load: "#2b2b2b",
  match: "#5a9d6a",
  gap: "#c25450",
  warn: "#b03a2e",
  warnSoft: "rgba(176,58,46,0.55)",
  warnFaint: "rgba(176,58,46,0.30)",
  ink: "#1a1a1a", inkSoft: "#666", rule: "#e6e2d9",
};

function baseLayout(extra) {
  return Object.assign({
    margin: {l: 56, r: 24, t: 18, b: 44},
    paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    font: {family: "Helvetica Neue, Arial, sans-serif", size: 12, color: C.inkSoft},
    legend: {orientation: "h", x: 0, y: 1.14, font: {size: 12, color: C.ink}, bgcolor: "rgba(0,0,0,0)"},
    xaxis: {gridcolor: C.rule, zeroline: false, linecolor: C.rule, ticks: "outside", tickcolor: C.rule},
    yaxis: {gridcolor: C.rule, zeroline: false, linecolor: C.rule, ticks: "outside", tickcolor: C.rule},
    hovermode: "x unified",
  }, extra || {});
}

const CONFIG = {responsive: true, displayModeBar: false};

// Populate text refs
document.getElementById("annual-total").textContent =
  "~" + Math.round(DATA.facility.wind_annual_mwh).toLocaleString() + " MWh";
document.getElementById("match-pct").textContent =
  DATA.buyer.hourly_match_proportional_pct.toFixed(1) + "%";
document.getElementById("match-pct-2").textContent =
  DATA.buyer.hourly_match_proportional_pct.toFixed(1) + "%";
document.getElementById("kept-mwh").textContent =
  Math.round(DATA.vertical.retained_mwh).toLocaleString();
document.getElementById("excess-mwh").textContent =
  Math.round(DATA.vertical.sold_excess_mwh).toLocaleString();
document.getElementById("excess-pct").textContent =
  DATA.vertical.sold_share_of_purchase_pct.toFixed(0) + "%";

// Common Y range across all weekly charts
const yMaxFacility = Math.ceil(Math.max.apply(null, DATA.week.wind_facility_mw) * 1.05);
const yMaxShare = Math.ceil(Math.max.apply(null, DATA.week.buyer_share_mw) * 1.15);

// ---------- Fig 1: facility only ----------
(function() {
  const x = DATA.week.hours;
  const trace = {
    x: x, y: DATA.week.wind_facility_mw,
    type: "scatter", mode: "lines",
    line: {color: C.wind, width: 2, shape: "spline", smoothing: 0.4},
    fill: "tozeroy", fillcolor: C.windFaint,
    name: "Wind facility output",
    hovertemplate: "Hour %{x}<br>%{y:.1f} MW<extra></extra>",
  };
  Plotly.newPlot("fig-facility", [trace], baseLayout({
    xaxis: {title: {text: "Hour of week", font: {size: 12}}, dtick: 24, range: [0, 167]},
    yaxis: {title: {text: "MW", font: {size: 12}}, range: [0, yMaxFacility]},
    showlegend: false,
  }), CONFIG);
})();

// ---------- Fig 2: facility (dotted) + three proportional buyer slices ----------
(function() {
  const x = DATA.week.hours;
  const buyer1 = DATA.week.wind_facility_mw.map(v => v / 3);
  const buyer2 = DATA.week.wind_facility_mw.map(v => v / 3);
  const buyer3 = DATA.week.wind_facility_mw.map(v => v / 3);
  const facility = {
    x: x, y: DATA.week.wind_facility_mw,
    type: "scatter", mode: "lines",
    line: {color: C.windSoft, width: 1.4, dash: "dot"},
    name: "Facility output",
    hovertemplate: "Facility · %{y:.1f} MW<extra></extra>",
  };
  function buyerBand(y, name, color) {
    return {
      x: x, y: y,
      type: "scatter", mode: "lines",
      line: {color: color, width: 1, shape: "spline", smoothing: 0.3},
      stackgroup: "buyers",
      fillcolor: color,
      name: name,
      hovertemplate: name + " · %{y:.2f} MW<extra></extra>",
    };
  }
  const totalLine = {
    x: x, y: DATA.week.wind_facility_mw,
    type: "scatter", mode: "lines",
    line: {color: C.buyerLine, width: 2.2, shape: "spline", smoothing: 0.3},
    name: "All buyers (100%)",
    hovertemplate: "All buyers · %{y:.2f} MW<extra></extra>",
  };
  Plotly.newPlot("fig-share", [
    facility,
    buyerBand(buyer1, "Buyer #1", C.buyer1),
    buyerBand(buyer2, "Buyer #2", C.buyer2),
    buyerBand(buyer3, "Buyer #3", C.buyer3),
    totalLine,
  ], baseLayout({
    xaxis: {title: {text: "Hour of week", font: {size: 12}}, dtick: 24, range: [0, 167]},
    yaxis: {title: {text: "MW", font: {size: 12}}, range: [0, yMaxFacility]},
  }), CONFIG);
})();

// ---------- Fig 3: + load + match (matched/gap/surplus) ----------
(function() {
  const x = DATA.week.hours;
  const share = DATA.week.buyer_share_mw;
  const load = DATA.week.load_mw;
  const matched = share.map((s, i) => Math.min(s, load[i]));
  const gap = load.map((l, i) => Math.max(0, l - share[i]));
  const surplus = share.map((s, i) => Math.max(0, s - load[i]));

  const matchedTrace = {
    x: x, y: matched, type: "scatter", mode: "lines",
    line: {color: "rgba(0,0,0,0)", width: 0},
    fill: "tozeroy", fillcolor: C.match,
    name: "Matched (counts)", stackgroup: "load",
    hovertemplate: "Matched · %{y:.2f} MW<extra></extra>",
  };
  const gapTrace = {
    x: x, y: gap, type: "scatter", mode: "lines",
    line: {color: "rgba(0,0,0,0)", width: 0},
    fill: "tonexty", fillcolor: C.gap,
    name: "Gap (grid serves)", stackgroup: "load",
    hovertemplate: "Gap · %{y:.2f} MW<extra></extra>",
  };
  const surplusBase = {
    x: x, y: load, type: "scatter", mode: "lines",
    line: {color: "rgba(0,0,0,0)", width: 0},
    showlegend: false, hoverinfo: "skip", stackgroup: "surplus",
  };
  const surplusTrace = {
    x: x, y: surplus, type: "scatter", mode: "lines",
    line: {color: "rgba(0,0,0,0)", width: 0},
    fill: "tonexty", fillcolor: C.windFaint,
    name: "Surplus", stackgroup: "surplus",
    hovertemplate: "Surplus · %{y:.2f} MW<extra></extra>",
  };
  const shapeLine = {
    x: x, y: share, type: "scatter", mode: "lines",
    line: {color: C.wind, width: 2.2, shape: "spline", smoothing: 0.3},
    name: "Buyer share",
    hovertemplate: "Buyer share · %{y:.2f} MW<extra></extra>",
  };
  const loadLine = {
    x: x, y: load, type: "scatter", mode: "lines",
    line: {color: C.load, width: 1.6, dash: "dash"},
    name: "Load (10 MW)",
    hovertemplate: "Load · %{y:.0f} MW<extra></extra>",
  };
  Plotly.newPlot("fig-match",
    [matchedTrace, gapTrace, surplusBase, surplusTrace, shapeLine, loadLine],
    baseLayout({
      xaxis: {title: {text: "Hour of week", font: {size: 12}}, dtick: 24, range: [0, 167]},
      yaxis: {title: {text: "MW", font: {size: 12}}, range: [0, yMaxShare]},
    }), CONFIG);
})();

// ---------- Fig 4: the sale — buyer keeps load-band, sells excess peaks ----------
(function() {
  const x = DATA.week.hours;
  const retained = DATA.week.retained_mw;
  const sold = DATA.week.sold_excess_mw;
  const load = DATA.week.load_mw;

  const retainedTrace = {
    x: x, y: retained, type: "scatter", mode: "lines",
    line: {color: C.wind, width: 1.4},
    fill: "tozeroy", fillcolor: C.windMed,
    name: "Buyer #1 retained (load-band)",
    stackgroup: "stack",
    hovertemplate: "Retained · %{y:.2f} MW<extra></extra>",
  };
  const soldTrace = {
    x: x, y: sold, type: "scatter", mode: "lines",
    line: {color: C.warn, width: 1.4},
    fill: "tonexty", fillcolor: C.warnSoft,
    name: "Sold to buyer #2 (excess peaks)",
    stackgroup: "stack",
    hovertemplate: "Sold · %{y:.2f} MW<extra></extra>",
  };
  const loadLine = {
    x: x, y: load, type: "scatter", mode: "lines",
    line: {color: C.load, width: 1.6, dash: "dash"},
    name: "Load (10 MW)",
    hovertemplate: "Load · %{y:.0f} MW<extra></extra>",
  };
  Plotly.newPlot("fig-sale", [retainedTrace, soldTrace, loadLine], baseLayout({
    xaxis: {title: {text: "Hour of week", font: {size: 12}}, dtick: 24, range: [0, 167]},
    yaxis: {title: {text: "MW", font: {size: 12}}, range: [0, yMaxShare]},
  }), CONFIG);
})();

// ---------- Fig 5: two buyers, three scenarios — toggleable ----------
(function() {
  const x = DATA.week.hours;
  const load = DATA.week.buyer2_load_mw;                 // 10 MW load (both buyers)
  const propShape = DATA.week.equal_buyer_prop_shape_mw; // equal proportional (14.65%)
  const retained = DATA.week.retained_mw;                // Buyer #1 load-band after cherry-pick
  const residual = DATA.week.sold_excess_mw;             // residual peaks
  const matchedProp = DATA.week.equal_buyer_prop_matched_mw;
  const matchedRetained = retained.map((s, i) => Math.min(s, load[i]));
  const matchedRes = DATA.week.buyer2_matched_residual_mw;
  const loadMw = load[0];

  // Y range — accommodate both shapes
  const maxAny = Math.max(
    Math.max.apply(null, propShape),
    Math.max.apply(null, retained),
    Math.max.apply(null, residual),
    11
  );
  const yMax = Math.ceil(maxAny * 1.1);

  const sharedLayout = baseLayout({
    margin: {l: 60, r: 24, t: 58, b: 46},
    legend: {orientation: "h", x: 0, y: 1.16, font: {size: 11, color: C.ink}, bgcolor: "rgba(0,0,0,0)"},
    xaxis: {
      dtick: 24, range: [0, 167], showticklabels: false,
      gridcolor: C.rule, zeroline: false, linecolor: C.rule, ticks: "outside", tickcolor: C.rule,
      domain: [0, 1],
    },
    yaxis: {
      title: {text: "Buyer #1 MW", font: {size: 12}},
      range: [0, yMax], domain: [0.57, 1],
      gridcolor: C.rule, zeroline: false, linecolor: C.rule, ticks: "outside", tickcolor: C.rule,
    },
    xaxis2: {
      title: {text: "Hour of week", font: {size: 12}},
      dtick: 24, range: [0, 167], domain: [0, 1], anchor: "y2",
      gridcolor: C.rule, zeroline: false, linecolor: C.rule, ticks: "outside", tickcolor: C.rule,
    },
    yaxis2: {
      title: {text: "Buyer #2 MW", font: {size: 12}},
      range: [0, yMax], domain: [0, 0.43], anchor: "x2",
      gridcolor: C.rule, zeroline: false, linecolor: C.rule, ticks: "outside", tickcolor: C.rule,
    },
    annotations: [
      {xref: "paper", yref: "paper", x: 0, y: 1.04, showarrow: false, xanchor: "left",
       text: "Buyer #1 profile", font: {family: "Helvetica Neue, Arial, sans-serif", size: 12, color: C.ink}},
      {xref: "paper", yref: "paper", x: 0, y: 0.47, showarrow: false, xanchor: "left",
       text: "Buyer #2 profile", font: {family: "Helvetica Neue, Arial, sans-serif", size: 12, color: C.ink}},
    ],
  });

  function axisFor(buyer) {
    return buyer === 1 ? {xaxis: "x", yaxis: "y"} : {xaxis: "x2", yaxis: "y2"};
  }

  function buildProfileTraces(buyer, shape, matched, color, label) {
    const axes = axisFor(buyer);
    const showSharedLegend = buyer === 1;
    const group = "buyer" + buyer;
    const gap = load.map((l, i) => Math.max(0, l - shape[i]));
    const surplus = shape.map((s, i) => Math.max(0, s - load[i]));
    return [
      {  // matched stack (green) — bottom
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: matched, type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        fill: "tozeroy", fillcolor: C.match,
        name: "Matched (counts for hourly)",
        showlegend: showSharedLegend,
        stackgroup: group + "-load",
        hovertemplate: "Matched · %{y:.2f} MW<extra></extra>",
      },
      {  // gap stack (red) — fills above matched up to load
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: gap, type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        fill: "tonexty", fillcolor: C.gap,
        name: "Gap (grid serves)",
        showlegend: showSharedLegend,
        stackgroup: group + "-load",
        hovertemplate: "Gap · %{y:.2f} MW<extra></extra>",
      },
      {  // surplus baseline (load) — invisible but anchors the next fill
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: load, type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        showlegend: false, hoverinfo: "skip", stackgroup: group + "-surplus",
      },
      {  // surplus (faint) — above load
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: surplus, type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        fill: "tonexty", fillcolor: C.warnFaint,
        name: "Surplus (wasted on hourly)",
        showlegend: showSharedLegend,
        stackgroup: group + "-surplus",
        hovertemplate: "Surplus · %{y:.2f} MW<extra></extra>",
      },
      {  // buyer shape line
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: shape, type: "scatter", mode: "lines",
        line: {color: color, width: 2, shape: "spline", smoothing: 0.3},
        name: label,
        hovertemplate: "Shape · %{y:.2f} MW<extra></extra>",
      },
      {  // load dashed
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: load, type: "scatter", mode: "lines",
        line: {color: C.load, width: 1.4, dash: "dash"},
        name: "Load (" + loadMw.toFixed(2) + " MW)",
        showlegend: showSharedLegend,
        hovertemplate: "Load · %{y:.2f} MW<extra></extra>",
      },
    ];
  }

  const buyer1Prop = buildProfileTraces(1, propShape, matchedProp, C.wind, "Buyer #1 shape");
  const buyer2Prop = buildProfileTraces(2, propShape, matchedProp, C.warn, "Buyer #2 shape");
  const tracesProportional = buyer1Prop.concat(buyer2Prop);

  const buyer1Retained = buildProfileTraces(1, retained, matchedRetained, C.wind, "Buyer #1 retained shape");
  const buyer2Residual = buildProfileTraces(2, residual, matchedRes, C.warn, "Buyer #2 residual shape");
  const tracesResidual = buyer1Retained.concat(buyer2Residual);

  // State 3 traces: residual reality + claimed-proportional overlay
  // The "double-counted" region is where claimed > residual (the over-claim).
  function buildBuyer2DefaultTraces() {
    const axes = axisFor(2);
    const claimedAboveActual = propShape.map((c, i) => Math.max(0, Math.min(c, load[i]) - Math.min(residual[i], load[i])));
    // Stack: actual matched (green) at bottom, then over-claim shaded on top
    return [
      {  // actual matched (green) - what they really deliver
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: matchedRes, type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        fill: "tozeroy", fillcolor: C.match,
        name: "Actually delivered (matched)",
        showlegend: false,
        stackgroup: "buyer2-default-load",
        hovertemplate: "Actual · %{y:.2f} MW<extra></extra>",
      },
      {  // over-claim shaded - the double count
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: claimedAboveActual, type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        fill: "tonexty", fillcolor: C.warnSoft,
        name: "Over-claim (double-counted with buyer #1)",
        stackgroup: "buyer2-default-load",
        hovertemplate: "Over-claim · %{y:.2f} MW<extra></extra>",
      },
      {  // gap that remains
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: load.map((l, i) => Math.max(0, l - Math.min(propShape[i], l))), type: "scatter", mode: "lines",
        line: {color: "rgba(0,0,0,0)", width: 0},
        fill: "tonexty", fillcolor: C.gap,
        name: "Reported gap (grid serves)",
        stackgroup: "buyer2-default-load",
        hovertemplate: "Gap · %{y:.2f} MW<extra></extra>",
      },
      {  // residual shape line (red, actual physics)
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: residual, type: "scatter", mode: "lines",
        line: {color: C.warn, width: 2, shape: "spline", smoothing: 0.3},
        name: "Buyer #2 actual residual",
        hovertemplate: "Actual residual · %{y:.2f} MW<extra></extra>",
      },
      {  // claimed proportional shape (dotted, the fiction)
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: propShape, type: "scatter", mode: "lines",
        line: {color: C.gap, width: 2, dash: "dot"},
        name: "Buyer #2 claimed (proportional)",
        hovertemplate: "Claimed · %{y:.2f} MW<extra></extra>",
      },
      {  // load dashed
        xaxis: axes.xaxis, yaxis: axes.yaxis,
        x: x, y: load, type: "scatter", mode: "lines",
        line: {color: C.load, width: 1.4, dash: "dash"},
        name: "Buyer #2 load (" + loadMw.toFixed(2) + " MW)",
        showlegend: false,
        hovertemplate: "Load · %{y:.2f} MW<extra></extra>",
      },
    ];
  }
  const tracesDoubleCount = buyer1Retained.concat(buildBuyer2DefaultTraces());

  const captionBothProp =
    'Nobody breaks shape in this scenario. Buyer #1 and Buyer #2 each hold an equal ' +
    'proportional share of 14.65% of every hour, applied to their own 10&nbsp;MW load. ' +
    'Both end up with the same moderate score of <strong>' +
    DATA.vertical.equal_buyer_prop_hourly_pct.toFixed(1) +
    '%</strong>. This is what "proportionally getting half right" looks like.';
  const captionVerticalHonest =
    'Buyer #1 cherry-picks the load-band of the combined pool, acquiring the matchable MWh ' +
    'from Buyer #2. Buyer #2 ends up with just the residual peaks. ' +
    'Buyer #1\'s score climbs to <strong>' +
    DATA.vertical.b1_cherry_hourly_pct.toFixed(1) +
    '%</strong> while Buyer #2\'s falls to <strong>' +
    DATA.vertical.b2_cherry_hourly_pct.toFixed(1) +
    '%</strong>. Both buyers are honest about what they hold, so no double counting ' +
    'happens. The cherry-pick is just a transfer of matching value between the two buyers.';
  const captionVerticalDefault =
    'The vertical split is the same as in the previous state. This time, Buyer #2 ' +
    'reads the default proportional rule and reports their score against the ' +
    '<strong>shape they originally bought</strong> (the red dotted line), even though ' +
    'their physical entitlement is now the residual peaks. The shaded red region is the ' +
    'over-claim. <strong>' +
    Math.round(DATA.vertical.b2_default_overclaim_mwh).toLocaleString() +
    '&nbsp;MWh</strong> of matching credit gets reported by Buyer #2 even though only ' +
    'Buyer #1\'s load-band can physically deliver it. Both buyers report the high score, ' +
    'even though the physics only supports one of those claims.';

  let plotted = false;
  function render(mode) {
    let traces, cap, b1Score, b2Score, dblCountMwh;
    if (mode === "both-proportional") {
      traces = tracesProportional;
      cap = captionBothProp;
      b1Score = DATA.vertical.equal_buyer_prop_hourly_pct;
      b2Score = DATA.vertical.equal_buyer_prop_hourly_pct;
      dblCountMwh = 0;
    } else if (mode === "vertical-honest") {
      traces = tracesResidual;
      cap = captionVerticalHonest;
      b1Score = DATA.vertical.b1_cherry_hourly_pct;
      b2Score = DATA.vertical.b2_cherry_hourly_pct;
      dblCountMwh = 0;
    } else { // vertical-default
      traces = tracesDoubleCount;
      cap = captionVerticalDefault;
      b1Score = DATA.vertical.b1_cherry_hourly_pct;
      b2Score = DATA.vertical.equal_buyer_prop_hourly_pct; // claimed
      dblCountMwh = DATA.vertical.b2_default_overclaim_mwh;
    }
    if (!plotted) {
      Plotly.newPlot("fig-double", traces, sharedLayout, CONFIG);
      plotted = true;
    } else {
      Plotly.react("fig-double", traces, sharedLayout, CONFIG);
    }
    document.getElementById("fig-double-cap-text").innerHTML = cap;
    document.getElementById("score-buyer1").textContent = b1Score.toFixed(1) + "%";
    document.getElementById("score-buyer2").textContent = b2Score.toFixed(1) + "%" +
      (mode === "vertical-default" ? " *" : "");
    document.getElementById("score-overclaim").textContent = dblCountMwh > 0
      ? Math.round(dblCountMwh).toLocaleString() + " MWh"
      : "0 MWh";
  }

  const buttons = document.querySelectorAll(".toggle-btn[data-mode]");
  buttons.forEach(btn => {
    btn.addEventListener("click", () => {
      buttons.forEach(b => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      render(btn.dataset.mode);
    });
  });

  render("both-proportional");
})();

// ---------- Fig 6: facility profile + buyer's claim (toggleable) ----------
(function() {
  const labels = DATA.monthly.labels;
  const facilityMwh = DATA.monthly.facility_mwh;
  const shapeVol = DATA.monthly.shape_volumetric_mwh;
  const shapeMon = DATA.monthly.shape_monthly_mwh;

  function buildTraces(buyerClaim) {
    // Buyer claim at the bottom, rest of facility production stacked on top.
    // In months where the buyer claims more than facility production (May
    // under monthly interpretation), the bar will still cap at facility.
    const claimVisible = buyerClaim.map((c, i) => Math.min(c, facilityMwh[i]));
    const rest = facilityMwh.map((f, i) => Math.max(0, f - claimVisible[i]));
    const surplusBeyond = buyerClaim.map((c, i) => Math.max(0, c - facilityMwh[i]));
    return [
      {
        type: "bar", x: labels, y: claimVisible,
        marker: {color: C.warn, line: {width: 0}},
        name: "Buyer's claim (within facility output)",
        hovertemplate: "%{x}: %{y:.0f} MWh claimed<extra></extra>",
      },
      {
        type: "bar", x: labels, y: rest,
        marker: {color: C.windSoft, line: {width: 0}},
        name: "Rest of facility production",
        hovertemplate: "%{x}: %{y:.0f} MWh other<extra></extra>",
      },
      {
        type: "bar", x: labels, y: surplusBeyond,
        marker: {color: "rgba(176,58,46,0.35)", line: {width: 0}},
        name: "Buyer claim beyond facility",
        hovertemplate: "%{x}: %{y:.0f} MWh<extra></extra>",
      },
    ];
  }

  const tracesVolumetric = buildTraces(shapeVol);
  const tracesMonthly = buildTraces(shapeMon);

  // Y range: max of (max facility, max buyer claim across both states)
  const yMax = Math.ceil(Math.max(
    Math.max.apply(null, facilityMwh),
    Math.max.apply(null, shapeVol),
    Math.max.apply(null, shapeMon)
  ) / 1000) * 1000;

  const layout = baseLayout({
    barmode: "stack",
    xaxis: {gridcolor: "rgba(0,0,0,0)"},
    yaxis: {title: {text: "MWh per month", font: {size: 12}}, range: [0, yMax]},
    bargap: 0.30,
  });

  const captionVolumetric =
    'The facility produces a different amount each month (faded blue is the rest of the ' +
    'pool). Read as a <strong>volumetric REC</strong>, the buyer\'s 22,558&nbsp;MWh ' +
    'purchase is a thin proportional slice (red) of every month\'s output. The buyer\'s ' +
    'hourly match works out to <strong>' +
    DATA.monthly.hourly_match_volumetric_pct.toFixed(1) + '%</strong>.';
  const captionMonthly =
    'Read as a <strong>"May REC"</strong>, the buyer\'s claim collapses into May only ' +
    'and overshoots May\'s entire production. The other eleven months get nothing from ' +
    'this contract. Hourly match drops to <strong>' +
    DATA.monthly.hourly_match_monthly_pct.toFixed(1) + '%</strong>.';

  let plotted = false;
  function renderMonthly(mode) {
    const isVol = (mode === "volumetric");
    const traces = isVol ? tracesVolumetric : tracesMonthly;
    const cap = isVol ? captionVolumetric : captionMonthly;
    const score = isVol
      ? DATA.monthly.hourly_match_volumetric_pct
      : DATA.monthly.hourly_match_monthly_pct;
    if (!plotted) {
      Plotly.newPlot("fig-monthly", traces, layout, CONFIG);
      plotted = true;
    } else {
      Plotly.react("fig-monthly", traces, layout, CONFIG);
    }
    document.getElementById("fig-monthly-cap-text").innerHTML = cap;
    document.getElementById("mscore-buyer").textContent = score.toFixed(1) + "%";
    const diff = score - DATA.monthly.hourly_match_volumetric_pct;
    document.getElementById("mscore-vs").textContent = isVol
      ? "baseline"
      : (diff >= 0 ? "+" : "") + diff.toFixed(1) + " pts";
    document.getElementById("mscore-ripple").textContent = isVol
      ? "none"
      : "breaks every peer's shape";
  }

  const monthlyButtons = document.querySelectorAll(".toggle-btn[data-monthly-mode]");
  monthlyButtons.forEach(btn => {
    btn.addEventListener("click", () => {
      monthlyButtons.forEach(b => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      renderMonthly(btn.dataset.monthlyMode);
    });
  });

  renderMonthly("volumetric");
})();

// ---------- Fig 7: year-long peer shape with May gap — 3-state toggle ----------
(function() {
  const days = DATA.monthly.peer_daily_pristine_mwh.map((_, i) => i);
  const pristine = DATA.monthly.peer_daily_pristine_mwh;
  const after = DATA.monthly.peer_daily_after_mwh;
  const mayStart = DATA.monthly.may_day_start;
  const mayEnd = DATA.monthly.may_day_end;

  // For "May removed" states, set May days to 0 so the fill drops cleanly to zero
  const afterShape = pristine.map((v, i) => (i >= mayStart && i < mayEnd) ? 0 : v);
  // May-only values (other days null) for ghost / double-count overlay
  const mayOnlyY = pristine.map((v, i) => (i >= mayStart && i < mayEnd) ? v : null);

  // STATE 1: Pristine pool — full year as a single proportional curve
  const tracesPristine = [{
    x: days, y: pristine,
    type: "scatter", mode: "lines",
    line: {color: C.wind, width: 1, shape: "spline", smoothing: 0.4},
    fill: "tozeroy", fillcolor: "rgba(59,138,168,0.30)",
    name: "Peer's proportional share (full year)",
    hovertemplate: "Day %{x}: %{y:.0f} MWh<extra></extra>",
  }];

  // STATE 2: May claimed, peer honestly drops it — the gap is the headline
  const tracesHonest = [
    {  // main shape with May zeroed — fill drops cleanly to 0 in May
      x: days, y: afterShape,
      type: "scatter", mode: "lines",
      line: {color: C.wind, width: 1, shape: "spline", smoothing: 0.4},
      fill: "tozeroy", fillcolor: "rgba(59,138,168,0.30)",
      name: "Peer still gets (proportional minus May)",
      hovertemplate: "Day %{x}: %{y:.0f} MWh<extra></extra>",
    },
    {  // dotted ghost of what was lost — only May days
      x: days, y: mayOnlyY,
      type: "scatter", mode: "lines",
      line: {color: C.warn, width: 1.5, dash: "dot"},
      connectgaps: false,
      name: "Removed (claimed monthly by someone else)",
      hovertemplate: "Day %{x}: -%{y:.0f} MWh removed<extra></extra>",
    },
  ];

  // STATE 3: Default — peer keeps claiming May (it's now double-counted)
  const tracesDefault = [
    {  // actually-delivered part (May zeroed)
      x: days, y: afterShape,
      type: "scatter", mode: "lines",
      line: {color: C.wind, width: 1, shape: "spline", smoothing: 0.4},
      fill: "tozeroy", fillcolor: "rgba(59,138,168,0.30)",
      name: "Actually delivered (proportional minus May)",
      hovertemplate: "Day %{x}: %{y:.0f} MWh<extra></extra>",
    },
    {  // May claim — solid red fill from zero, double-counted
      x: days, y: mayOnlyY,
      type: "scatter", mode: "lines",
      line: {color: C.warn, width: 1.5},
      fill: "tozeroy", fillcolor: "rgba(176,58,46,0.55)",
      connectgaps: false,
      name: "Double-counted (claimed by peer AND May buyer)",
      hovertemplate: "Day %{x}: %{y:.0f} MWh double-counted<extra></extra>",
    },
  ];

  const lostMayTotal = pristine.slice(mayStart, mayEnd).reduce((a, b) => a + b, 0);

  const captionPristine =
    'No shape-breaking has happened yet. The peer\'s 22,558&nbsp;MWh volumetric REC ' +
    'spreads proportionally across the full year, producing a continuous wind shape ' +
    'that includes the strong spring peak May usually delivers. Annual hourly match ' +
    'lands at <strong>' + DATA.monthly.peer_hourly_match_pristine_pct.toFixed(1) +
    '%</strong>.';
  const captionHonest =
    'Someone else has claimed May as a monthly REC. May drops to zero in the peer\'s ' +
    'shape, visible as a 31-day gap right where wind production peaked. The peer did ' +
    'nothing wrong but lost the year\'s strongest month anyway. Hourly match falls to ' +
    '<strong>' + DATA.monthly.peer_hourly_match_after_pct.toFixed(1) + '%</strong>.';
  const captionDefault =
    'The situation is the same as before, but the peer reads the default proportional ' +
    'rule and keeps claiming May at the original level. The red May section now gets ' +
    'claimed by both the peer (via the proportional default) and the upstream buyer ' +
    'who reframed it as a monthly REC. <strong>' +
    Math.round(lostMayTotal).toLocaleString() +
    '&nbsp;MWh</strong> ends up double-counted in May alone. The same ripple lands on ' +
    'every volumetric peer who ever bought from this facility, across every batch.';

  // X-axis with month-boundary ticks
  const monthStarts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
  const monthLabels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  const yMax = Math.ceil(Math.max.apply(null, pristine) / 20) * 20;
  const layout = baseLayout({
    xaxis: {
      tickvals: monthStarts,
      ticktext: monthLabels,
      range: [0, 364],
      gridcolor: C.rule,
      title: {text: "Day of year", font: {size: 12}},
    },
    yaxis: {
      title: {text: "MWh per day (peer's matched share)", font: {size: 12}},
      range: [0, yMax],
    },
    shapes: [{
      type: "rect",
      xref: "x", yref: "paper",
      x0: mayStart, x1: mayEnd - 1,
      y0: 0, y1: 1,
      fillcolor: "rgba(176,58,46,0.05)",
      line: {width: 0},
      layer: "below",
    }],
  });

  let plotted = false;
  function renderRipple(mode) {
    let traces, cap, score, dropTxt, doubleTxt;
    const pristineScore = DATA.monthly.peer_hourly_match_pristine_pct;
    const afterScore = DATA.monthly.peer_hourly_match_after_pct;
    const drop = DATA.monthly.peer_drop_pts;
    const doubleMwh = Math.round(lostMayTotal);
    if (mode === "pristine") {
      traces = tracesPristine; cap = captionPristine;
      score = pristineScore; dropTxt = "baseline"; doubleTxt = "0 MWh";
    } else if (mode === "honest") {
      traces = tracesHonest; cap = captionHonest;
      score = afterScore;
      dropTxt = "-" + drop.toFixed(1) + " pts";
      doubleTxt = "0 MWh";
    } else { // default
      traces = tracesDefault; cap = captionDefault;
      score = pristineScore;
      dropTxt = "baseline (claimed)";
      doubleTxt = doubleMwh.toLocaleString() + " MWh";
    }
    if (!plotted) {
      Plotly.newPlot("fig-ripple", traces, layout, CONFIG);
      plotted = true;
    } else {
      Plotly.react("fig-ripple", traces, layout, CONFIG);
    }
    document.getElementById("fig-ripple-cap-text").innerHTML = cap;
    document.getElementById("pscore-buyer").textContent = score.toFixed(1) + "%" +
      (mode === "default" ? " *" : "");
    document.getElementById("pscore-drop").textContent = dropTxt;
    document.getElementById("pscore-double").textContent = doubleTxt;
  }

  const buttons = document.querySelectorAll(".toggle-btn[data-ripple-mode]");
  buttons.forEach(btn => {
    btn.addEventListener("click", () => {
      buttons.forEach(b => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      renderRipple(btn.dataset.rippleMode);
    });
  });

  renderRipple("pristine");
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
