import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from scipy.stats import linregress
from statsmodels.tsa.stattools import acf, adfuller
import requests 
import logging 

# --- Page Configuration ---
st.set_page_config(
    page_title="Leverage Liquidation Time Analyzer (Thalex Funding)",
    page_icon="⏳",
    layout="wide",
)

# --- Configure Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')

# --- Thalex API Configuration ---
THALEX_API_BASE_URL = "https://thalex.com/api/v2/public"
REQUEST_TIMEOUT = 10

# --- Core Logic Functions ---

@st.cache_data(ttl=300)
def get_thalex_ticker_data(thalex_instrument_name: str):
    """Fetches ticker data from Thalex for a specific instrument."""
    url = f"{THALEX_API_BASE_URL}/ticker"
    params = {"instrument_name": thalex_instrument_name}
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        if "result" in data:
            return data["result"]
        elif "error" in data:
            st.error(f"Thalex API Error for {thalex_instrument_name} ticker: {data['error'].get('message', 'Unknown error')}")
            logging.error(f"Thalex API Error for {thalex_instrument_name} ticker: {data['error']}")
            return None
        return None
    except requests.exceptions.HTTPError as http_err:
        st.error(f"Thalex HTTP Error for {thalex_instrument_name} ticker: {http_err}")
        logging.error(f"Thalex HTTP Error for {thalex_instrument_name} ticker: {http_err}")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"Thalex Request Error for {thalex_instrument_name} ticker: {e}")
        logging.error(f"Thalex Request Error for {thalex_instrument_name} ticker: {e}")
        return None
    except Exception as e:
        st.error(f"Unexpected error fetching Thalex ticker for {thalex_instrument_name}: {e}")
        logging.error(f"Unexpected error fetching Thalex ticker for {thalex_instrument_name}: {e}", exc_info=True)
        return None

@st.cache_data(ttl=300)
def fetch_data(ccxt_pair_for_ohlcv: str, thalex_perp_instrument_name: str):
    """
    Fetches historical OHLCV from CCXT (Kraken Futures) and live mark price + funding data from Thalex.
    Returns a dictionary with all fetched data.
    """
    try:
        # --- CCXT Data Fetching (for OHLCV) ---
        exchange_ccxt = ccxt.krakenfutures({'enableRateLimit': True})
        ohlcv_30d = exchange_ccxt.fetch_ohlcv(ccxt_pair_for_ohlcv, timeframe='1d', limit=30)
        ohlcv_365d = exchange_ccxt.fetch_ohlcv(ccxt_pair_for_ohlcv, timeframe='1d', limit=365)

        # --- Thalex Data Fetching (for Mark Price and Funding Rate) ---
        thalex_ticker_data = get_thalex_ticker_data(thalex_perp_instrument_name)
        if thalex_ticker_data is None:
            st.error(f"Could not fetch live data from Thalex for {thalex_perp_instrument_name}.")
            return None

        mark_price = float(thalex_ticker_data.get('mark_price', 0))
        if mark_price == 0:
            st.error(f"Invalid mark price (0) received from Thalex for {thalex_perp_instrument_name}.")
            return None

        # Determine the daily funding rate from Thalex data
        # Priority: 1. average_funding_rate_24h (if valid)
        #           2. funding_rate (interval rate, assuming 3 periods/day if not specified)
        thalex_daily_funding_rate = np.nan
        funding_rate_source = "N/A"

        avg_fr_24h_str = thalex_ticker_data.get('average_funding_rate_24h')
        if avg_fr_24h_str is not None:
            try:
                avg_fr_24h = float(avg_fr_24h_str)
                if pd.notna(avg_fr_24h):
                    thalex_daily_funding_rate = avg_fr_24h
                    funding_rate_source = "Thalex 24h Avg Rate"
                    logging.info(f"Using Thalex average_funding_rate_24h: {thalex_daily_funding_rate}")
            except (ValueError, TypeError):
                logging.warning(f"Could not parse average_funding_rate_24h: {avg_fr_24h_str}")
        
        if pd.isna(thalex_daily_funding_rate): # Fallback to interval rate
            fr_interval_str = thalex_ticker_data.get('funding_rate')
            if fr_interval_str is not None:
                try:
                    fr_interval = float(fr_interval_str)
                    if pd.notna(fr_interval):
                        # Assume 8-hour funding periods if not specified, so 3 periods per day
                        # Thalex `funding_rate` is a rate for the interval.
                        num_funding_periods_per_day = 3 # Common assumption for 8-hour periods
                        thalex_daily_funding_rate = fr_interval * num_funding_periods_per_day
                        funding_rate_source = f"Thalex Interval Rate x{num_funding_periods_per_day}"
                        logging.info(f"Using Thalex funding_rate_interval: {fr_interval}, daily est: {thalex_daily_funding_rate}")
                except (ValueError, TypeError):
                     logging.warning(f"Could not parse funding_rate_interval: {fr_interval_str}")
        
        if pd.isna(thalex_daily_funding_rate):
            logging.warning(f"Could not determine a valid daily funding rate from Thalex for {thalex_perp_instrument_name}. Defaulting to 0.")
            thalex_daily_funding_rate = 0.0 # Default if neither is available
            funding_rate_source = "Thalex Data N/A - Using 0"


        return {
            "mark_price": mark_price,
            "thalex_daily_funding_rate": thalex_daily_funding_rate,
            "thalex_funding_rate_source": funding_rate_source,
            "ohlcv_30d": ohlcv_30d,
            "ohlcv_365d": ohlcv_365d,
            "thalex_instrument": thalex_perp_instrument_name
        }
    except Exception as e:
        st.error(f"Error in fetch_data for {ccxt_pair_for_ohlcv} (CCXT) or {thalex_perp_instrument_name} (Thalex): {e}")
        logging.error(f"Error in fetch_data: {e}", exc_info=True)
        return None


def process_data_and_calculate_metrics(data):
    """Processes raw data to calculate volatility, drift, and OU parameters."""
    try:
        prices_30d = [float(candle[4]) for candle in data['ohlcv_30d'] if candle and len(candle) > 4 and isinstance(candle[4], (int, float)) and float(candle[4]) > 0]
        if len(prices_30d) < 2:
            return None, "Insufficient valid price data (last 30 days) for volatility calculation."
        daily_pct_changes = [(prices_30d[i] - prices_30d[i-1]) / prices_30d[i-1] for i in range(1, len(prices_30d))]
        actual_volatility = np.std(daily_pct_changes) * np.sqrt(365)

        prices_365d = [float(candle[4]) for candle in data['ohlcv_365d'] if candle and len(candle) > 4 and isinstance(candle[4], (int, float)) and float(candle[4]) > 0]
        if len(prices_365d) < 30: 
            return None, "Insufficient valid price data (last 365 days) for drift/max_vol analysis."
        
        rolling_volatilities = []
        window = 30
        if len(prices_365d) >= window:
            for i in range(len(prices_365d) - window + 1):
                window_prices = prices_365d[i:i + window]
                if len(window_prices) < 2: continue
                window_pct_changes = [(window_prices[j] - window_prices[j-1]) / window_prices[j-1] for j in range(1, len(window_prices))]
                if not window_pct_changes: continue
                window_vol = np.std(window_pct_changes) * np.sqrt(365)
                rolling_volatilities.append(window_vol)
        max_volatility = max(rolling_volatilities) if rolling_volatilities else actual_volatility 

        log_returns = np.diff(np.log(prices_365d))
        if len(log_returns) < 2: return None, "Insufficient log returns for OU model."

        x_t = log_returns[:-1]; x_t1 = log_returns[1:]
        if len(x_t) == 0: return None, "Not enough data for OU regression (x_t empty)."
        delta_x = x_t1 - x_t
        
        theta, mu = 0.0, 0.0 # Initialize
        try:
            slope, intercept, _, _, _ = linregress(x_t, delta_x)
            if slope != 0: theta = -slope; mu = intercept / theta if theta != 0 else 0.0
        except ValueError as ve: logging.warning(f"Linregress error for OU model: {ve}. Using default theta/mu."); theta, mu = 0.0, 0.0


        prices_last_7_days = prices_365d[-7:]
        drift_7days = 0.0
        if len(prices_last_7_days) >= 2:
            returns_last_7_days = np.diff(np.log(prices_last_7_days))
            drift_7days = np.sum(returns_last_7_days) * 0.5 

        autocorr = acf(log_returns, nlags=1, fft=False)[1] if len(log_returns) > 1 else np.nan
        adf_statistic, adf_p_value = np.nan, np.nan
        try:
            if len(log_returns) > 4 : # adfuller needs some minimum observations
                adf_result = adfuller(log_returns)
                adf_statistic, adf_p_value = adf_result[0], adf_result[1]
        except Exception as adf_e: logging.warning(f"ADF test failed: {adf_e}")
        
        return {
            "actual_volatility": actual_volatility, "max_volatility": max_volatility,
            "ou_theta": theta, "ou_mu": mu, "drift_7days": drift_7days,
            "autocorr_lag1": autocorr, "adf_statistic": adf_statistic, "adf_p_value": adf_p_value,
        }, None
    except Exception as e:
        logging.error(f"Error in process_data_and_calculate_metrics: {e}", exc_info=True)
        return None, f"An error occurred during data processing: {e}"

def build_liquidation_matrix(metrics, config, thalex_daily_funding_rate): # Parameter name changed
    """Builds the final adjusted liquidation time matrix using Thalex daily funding rate."""
    max_vol_capped = min(metrics['max_volatility'], config['max_volatility_cap'])
    min_vol_for_graph = metrics['actual_volatility'] * 100 * 0.8 
    max_vol_for_graph_calc = round(max_vol_capped * config['vol_jump_factor'] * 100, 2)
    max_vol_for_graph = max(max_vol_for_graph_calc, metrics['actual_volatility'] * 100 * 1.2) 
    
    vol_step = 10
    vol_levels_base = np.arange(max(10, round(min_vol_for_graph / vol_step) * vol_step), max_vol_for_graph + vol_step, vol_step)
    vol_levels = np.unique(np.append(vol_levels_base, round(metrics['actual_volatility'] * 100, 1) )) 
    vol_levels.sort(); vol_levels = np.maximum(vol_levels, 1.0) 
    leverages = np.arange(10, 101, 10)
    
    adjusted_matrix = {}
    for vol in vol_levels:
        adjusted_matrix[vol] = {}
        for lev in leverages:
            distance = 1 / lev; vol_decimal = (vol / 100)
            time_days_base = float('inf') if vol_decimal == 0 else (distance / vol_decimal) ** 2 * 365
            
            drift_adjustment = 1.0 
            if pd.notna(metrics['ou_mu']) and pd.notna(metrics['drift_7days']) and pd.notna(metrics['ou_theta']):
                if metrics['ou_theta'] != 0:
                    time_years_base = time_days_base / 365
                    ou_term = (metrics['drift_7days'] - metrics['ou_mu']) * np.exp(-metrics['ou_theta'] * time_years_base)
                    drift_adjustment = 1 + (metrics['ou_mu'] + ou_term)
                else: drift_adjustment = 1 + metrics['drift_7days'] 
                drift_adjustment = min(max(drift_adjustment, 1.0 / config['drift_cap']), config['drift_cap'])

            funding_scale = 1.5 if pd.notna(metrics['drift_7days']) and metrics['drift_7days'] < 0 else 1.0
            # Use the passed thalex_daily_funding_rate directly
            total_funding_impact = thalex_daily_funding_rate * min(time_days_base, config['funding_cap_days']) * funding_scale
            funding_adjustment = max(1 - total_funding_impact, 0.1) 
            
            adjusted_time = time_days_base * drift_adjustment * funding_adjustment
            adjusted_matrix[vol][lev] = max(adjusted_time, 0.01) 
            
    return adjusted_matrix, vol_levels, leverages

# find_ideal_leverage and plot_liquidation_heatmap remain the same as your last correct version
def find_ideal_leverage(adjusted_matrix, metrics, config):
    target_trade_days = config['target_trade_days']
    vol_actual_pct = metrics['actual_volatility'] * 100
    if not adjusted_matrix: return None, float('inf')
    vol_key = min(adjusted_matrix.keys(), key=lambda x: abs(x - vol_actual_pct))
    ideal_leverage = None; min_margin_of_safety_days = -float('inf')
    if vol_key not in adjusted_matrix: return None, float('inf')
    for lev, time_to_liq_days in adjusted_matrix[vol_key].items():
        if pd.isna(time_to_liq_days): continue
        margin_of_safety = time_to_liq_days - target_trade_days
        if margin_of_safety >= 0:
            if ideal_leverage is None or lev > ideal_leverage :
                ideal_leverage = lev
                min_margin_of_safety_days = margin_of_safety
    return ideal_leverage, min_margin_of_safety_days if ideal_leverage is not None else -float('inf')

def plot_liquidation_heatmap(matrix_data, vol_levels, leverages):
    if not matrix_data or not vol_levels.size or not leverages.size:
        fig, ax = plt.subplots(); ax.text(0.5, 0.5, "Not enough data for heatmap.", ha='center', va='center'); return fig
    heatmap_data_list = []
    for vol in vol_levels:
        row = [];
        for lev in leverages: row.append(matrix_data.get(vol, {}).get(lev, np.nan))
        heatmap_data_list.append(row)
    heatmap_data = np.array(heatmap_data_list)
    if np.all(np.isnan(heatmap_data)):
        fig, ax = plt.subplots(); ax.text(0.5, 0.5, "All heatmap values are NaN.", ha='center', va='center'); return fig
    vol_labels = [f"{vol:.1f}%" for vol in vol_levels]; lev_labels = [f"{lev}x" for lev in leverages]
    fig, ax = plt.subplots(figsize=(14, 10)); cmap = sns.color_palette("viridis_r", as_cmap=True)
    vmin_data = np.nanmin(heatmap_data[heatmap_data > 0]) if np.any(heatmap_data > 0) else 0.1
    vmax_data = np.nanmax(heatmap_data)
    norm = None
    if not (pd.isna(vmin_data) or pd.isna(vmax_data) or vmin_data >= vmax_data):
        norm = LogNorm(vmin=max(0.01, vmin_data), vmax=vmax_data)
    sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap=cmap, xticklabels=lev_labels, yticklabels=vol_labels, norm=norm, cbar_kws={'label': 'Expected Days to Liquidation (Log Scale if applicable)'}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Expected Time to Liquidation (Days) - Adjusted for Drift & Funding", fontsize=16); ax.set_xlabel("Leverage", fontsize=12); ax.set_ylabel("Annualized Volatility (%)", fontsize=12); plt.tight_layout(); return fig

# --- Streamlit UI ---
st.title("Leveraged Futures Liquidation Time Analyzer (Thalex Funding)")
with st.sidebar:
    st.header("Instrument Selection")
    pair_mapping = {
        "BTC Perpetual (Kraken Futures OHLCV / Thalex Funding)": ("BTC/USD:USD", "BTC-PERPETUAL"),
        "ETH Perpetual (Kraken Futures OHLCV / Thalex Funding)": ("ETH/USD:USD", "ETH-PERPETUAL"),
    }
    selected_display_pair = st.selectbox("Select Trading Pair", list(pair_mapping.keys()))
    selected_ccxt_pair, selected_thalex_instrument = pair_mapping[selected_display_pair]
    st.header("Model Configuration");
    with st.expander("Adjust Model Parameters", expanded=False):
        config_drift_cap = st.slider("Drift Cap Factor", 1.0, 3.0, 1.5, 0.1)
        config_funding_cap_days = st.slider("Funding Cap (Days)", 1, 90, 30, 1)
        config_target_trade_days = st.number_input("Target Trade Duration (Days)", 1, 30, 3, 1)
        config_max_volatility_cap = st.slider("Max Volatility Cap (%)", 50.0, 300.0, 150.0, 10.0)
        config_vol_jump_factor = st.slider("Volatility Jump Factor", 1.0, 2.0, 1.2, 0.05)
    calculate_button = st.button("▶️ Run Analysis", type="primary", use_container_width=True)

if calculate_button:
    CONFIG = {'drift_cap': config_drift_cap, 'funding_cap_days': config_funding_cap_days,
              'target_trade_days': config_target_trade_days, 'max_volatility_cap': config_max_volatility_cap / 100.0,
              'vol_jump_factor': config_vol_jump_factor}
    with st.spinner(f"Fetching data and running analysis for {selected_display_pair}..."):
        raw_data = fetch_data(selected_ccxt_pair, selected_thalex_instrument)
        if raw_data is None: st.error("Failed to fetch data."); st.stop()
        metrics, error_msg = process_data_and_calculate_metrics(raw_data)
        if error_msg: st.error(f"Data Processing Error: {error_msg}"); st.stop()
        if metrics is None: st.error("Failed to calculate metrics."); st.stop()

        st.subheader("Live Market Conditions")
        # Use the thalex_daily_funding_rate directly from raw_data
        actual_thalex_daily_funding_rate = raw_data.get('thalex_daily_funding_rate', 0.0)
        funding_source_display = raw_data.get('thalex_funding_rate_source', 'N/A')

        col1, col2, col3 = st.columns(3)
        col1.metric("Thalex Mark Price", f"${raw_data['mark_price']:,.2f}")
        col2.metric(f"Thalex Daily Funding", f"{actual_thalex_daily_funding_rate:.4%}", help=f"Source: {funding_source_display}. Positive: longs pay shorts.")
        col3.metric("Current Ann. Volatility", f"{metrics['actual_volatility'] * 100:.2f}%", help="Based on daily Kraken Futures OHLCV.")
        
        st.subheader("Liquidation Time Heatmap")
        # Pass the actual_thalex_daily_funding_rate to the matrix builder
        adjusted_matrix, vol_levels, leverages = build_liquidation_matrix(metrics, CONFIG, actual_thalex_daily_funding_rate)
        if not adjusted_matrix: st.warning("Could not generate liquidation matrix.")
        else: fig = plot_liquidation_heatmap(adjusted_matrix, vol_levels, leverages); st.pyplot(fig)
        
        st.subheader("Recommendation"); ideal_lev, safety_margin_days = find_ideal_leverage(adjusted_matrix, metrics, CONFIG)
        if ideal_lev is not None:
            st.success(f"**Ideal Max Leverage for a {CONFIG['target_trade_days']}-Day Horizon: {ideal_lev}x**")
            if safety_margin_days >=0: st.write(f"Est. safety margin: **{safety_margin_days:.2f} days** beyond target at current vol ({metrics['actual_volatility']*100:.1f}%).")
            else: st.write(f"Est. time to liq at {ideal_lev}x: {CONFIG['target_trade_days'] + safety_margin_days:.2f} days (less than target).")
        else: st.warning(f"No leverage (10x-100x) found for {CONFIG['target_trade_days']}-day hold. Market too volatile or consider shorter horizon/lower leverage.")
            
        with st.expander("Advanced Model Details & Statistics"):
            st.write("**OU Mean-Reversion Model (daily log returns)**"); st.write(f"- Theta (θ): {metrics['ou_theta']:.4f}"); st.write(f"- Mu (μ): {metrics['ou_mu']:.6f}"); st.write(f"- Recent 7-day Drift Factor (annualized): {metrics['drift_7days'] * 365:.2%}")
            st.write("**Stationarity & Autocorrelation (daily log returns)**"); st.write(f"- ADF Stat: {metrics['adf_statistic']:.4f}"); st.write(f"- ADF p-value: {metrics['adf_p_value']:.4f} " + ("(Suggests stationarity)" if pd.notna(metrics['adf_p_value']) and metrics['adf_p_value'] < 0.05 else "(Fails to reject non-stationarity or N/A)")); st.write(f"- Autocorr (Lag 1): {metrics['autocorr_lag1']:.4f}")
            st.write("**Volatility Environment (Kraken Futures OHLCV)**"); st.write(f"- Max 30-Day Rolling Vol (Last Year): {metrics['max_volatility']*100:.2f}%")
else:
    st.info("⬅️ Adjust parameters in the sidebar and click **Run Analysis**.")
