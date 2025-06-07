import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from scipy.stats import linregress
from statsmodels.tsa.stattools import acf, adfuller
import requests # Added for Thalex API calls
import logging # Added for better logging

# --- Page Configuration ---
st.set_page_config(
    page_title="Leverage Liquidation Time Analyzer (Thalex Funding)",
    page_icon="⏳",
    layout="wide",
)

# --- Configure Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')

# --- Thalex API Configuration (NEW) ---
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


@st.cache_data(ttl=300)  # Cache data for 5 minutes
def fetch_data(pair: str, thalex_perp_instrument_name: str): # Added thalex_perp_instrument_name
    """Fetches all required live and historical data."""
    try:
        # --- CCXT Data Fetching (for OHLCV) ---
        exchange_ccxt = ccxt.krakenfutures({'enableRateLimit': True}) # Keep using KrakenFutures for OHLCV
        ohlcv_30d = exchange_ccxt.fetch_ohlcv(pair, timeframe='1d', limit=30)
        ohlcv_365d = exchange_ccxt.fetch_ohlcv(pair, timeframe='1d', limit=365)

        # --- Thalex Data Fetching (for Mark Price and Funding Rate) ---
        thalex_ticker_data = get_thalex_ticker_data(thalex_perp_instrument_name)
        if thalex_ticker_data is None:
            st.error(f"Could not fetch live data from Thalex for {thalex_perp_instrument_name}.")
            return None

        mark_price = float(thalex_ticker_data.get('mark_price', 0))
        # Thalex `funding_rate`: "Current rate at which long position pays and short position earns, in funding interval."
        # This is likely the rate for the interval (e.g., if 0.01%, it's 0.0001).
        # The `average_funding_rate_24h` might be more directly comparable if available and suitable.
        # For now, using `funding_rate`.
        funding_rate_interval = float(thalex_ticker_data.get('funding_rate', 0))
        # Also fetch average_funding_rate_24h if we want to use it directly
        avg_funding_rate_24h = float(thalex_ticker_data.get('average_funding_rate_24h', np.nan))


        if mark_price == 0:
            st.error(f"Invalid mark price (0) received from Thalex for {thalex_perp_instrument_name}.")
            return None

        return {
            "mark_price": mark_price,
            "funding_rate_interval": funding_rate_interval, # This is the rate for the funding interval
            "average_funding_rate_24h": avg_funding_rate_24h, # This is already a 24h average rate
            "ohlcv_30d": ohlcv_30d,
            "ohlcv_365d": ohlcv_365d,
            "thalex_instrument": thalex_perp_instrument_name
        }
    except Exception as e:
        st.error(f"Error fetching data for {pair} (CCXT) or {thalex_perp_instrument_name} (Thalex): {e}")
        logging.error(f"Error in fetch_data: {e}", exc_info=True)
        return None

def process_data_and_calculate_metrics(data):
    """Processes raw data to calculate volatility, drift, and OU parameters."""
    try:
        prices_30d = [float(candle[4]) for candle in data['ohlcv_30d'] if candle and len(candle) > 4 and float(candle[4]) > 0]
        if len(prices_30d) < 2:
            return None, "Insufficient valid price data (last 30 days) for volatility calculation."
        daily_pct_changes = [(prices_30d[i] - prices_30d[i-1]) / prices_30d[i-1] for i in range(1, len(prices_30d))]
        actual_volatility = np.std(daily_pct_changes) * np.sqrt(365)

        prices_365d = [float(candle[4]) for candle in data['ohlcv_365d'] if candle and len(candle) > 4 and float(candle[4]) > 0]
        if len(prices_365d) < 30: # Need at least 30 days for a 30-day rolling window
            return None, "Insufficient valid price data (last 365 days) for drift/max_vol analysis."
        
        rolling_volatilities = []
        window = 30
        if len(prices_365d) >= window:
            for i in range(len(prices_365d) - window + 1):
                window_prices = prices_365d[i:i + window]
                if len(window_prices) < 2: continue # Need at least 2 prices for pct_change
                window_pct_changes = [(window_prices[j] - window_prices[j-1]) / window_prices[j-1] for j in range(1, len(window_prices))]
                if not window_pct_changes: continue
                window_vol = np.std(window_pct_changes) * np.sqrt(365)
                rolling_volatilities.append(window_vol)
        max_volatility = max(rolling_volatilities) if rolling_volatilities else actual_volatility # Fallback to actual_vol if no rolling data

        log_returns = np.diff(np.log(prices_365d))
        if len(log_returns) < 2: # Need at least 2 log returns for regression
             return None, "Insufficient log returns for OU model fitting."

        x_t = log_returns[:-1]
        x_t1 = log_returns[1:]
        if len(x_t) == 0: # Check if x_t is empty
             return None, "Not enough data points for OU model regression (x_t empty)."

        delta_x = x_t1 - x_t
        # Use try-except for linregress as it can fail with insufficient distinct points
        try:
            slope, intercept, _, _, _ = linregress(x_t, delta_x)
            if slope == 0: # Avoid division by zero if slope is exactly zero
                theta = 0.0
                mu = 0.0
            else:
                theta = -slope / 1.0  # dt = 1 day
                mu = intercept / (theta * 1.0) if theta != 0 else 0.0
        except ValueError as ve:
            return None, f"Linregress error for OU model: {ve}. Data might be too uniform."

        prices_last_7_days = prices_365d[-7:]
        if len(prices_last_7_days) < 2:
            drift_7days = 0.0 # Not enough data for 7-day drift
        else:
            returns_last_7_days = np.diff(np.log(prices_last_7_days))
            drift_7days = np.sum(returns_last_7_days) * 0.5

        autocorr = acf(log_returns, nlags=1, fft=False)[1] if len(log_returns) > 1 else np.nan
        try:
            adf_result = adfuller(log_returns)
            adf_statistic = adf_result[0]
            adf_p_value = adf_result[1]
        except Exception as adf_e: # Catch potential errors from adfuller (e.g. too few observations)
            logging.warning(f"ADF test failed: {adf_e}")
            adf_statistic = np.nan
            adf_p_value = np.nan
        
        return {
            "actual_volatility": actual_volatility,
            "max_volatility": max_volatility,
            "ou_theta": theta,
            "ou_mu": mu,
            "drift_7days": drift_7days,
            "autocorr_lag1": autocorr,
            "adf_statistic": adf_statistic,
            "adf_p_value": adf_p_value,
        }, None
    except Exception as e:
        logging.error(f"Error in process_data_and_calculate_metrics: {e}", exc_info=True)
        return None, f"An error occurred during data processing: {e}"

def build_liquidation_matrix(metrics, config, funding_rate_daily_actual): # Changed param name
    """Builds the final adjusted liquidation time matrix."""
    max_vol_capped = min(metrics['max_volatility'], config['max_volatility_cap'])
    # Ensure max_vol_for_graph is at least slightly higher than actual_volatility for a reasonable range
    min_vol_for_graph = metrics['actual_volatility'] * 100 * 0.8 # 80% of current vol
    max_vol_for_graph_calc = round(max_vol_capped * config['vol_jump_factor'] * 100, 2)
    max_vol_for_graph = max(max_vol_for_graph_calc, metrics['actual_volatility'] * 100 * 1.2) # At least 20% above current
    
    vol_step = 10
    # Ensure vol_levels includes points around actual_volatility
    vol_levels_base = np.arange(max(10, round(min_vol_for_graph / vol_step) * vol_step), max_vol_for_graph + vol_step, vol_step)
    vol_levels = np.unique(np.append(vol_levels_base, round(metrics['actual_volatility'] * 100, 1) )) # Add actual vol, rounded
    vol_levels.sort()
    vol_levels = np.maximum(vol_levels, 1.0) # Ensure no zero or negative vol

    leverages = np.arange(10, 101, 10)
    
    adjusted_matrix = {}
    for vol in vol_levels:
        adjusted_matrix[vol] = {}
        for lev in leverages:
            distance = 1 / lev
            vol_decimal = (vol / 100)
            if vol_decimal == 0: # Avoid division by zero
                time_days_base = float('inf')
            else:
                time_years_base = (distance / vol_decimal) ** 2
                time_days_base = time_years_base * 365
            
            drift_adjustment = 1.0 # Default no adjustment
            if pd.notna(metrics['ou_mu']) and pd.notna(metrics['drift_7days']) and pd.notna(metrics['ou_theta']):
                if metrics['ou_theta'] != 0: # Avoid issues if theta is zero
                    ou_term = (metrics['drift_7days'] - metrics['ou_mu']) * np.exp(-metrics['ou_theta'] * time_years_base)
                    drift_adjustment = 1 + (metrics['ou_mu'] + ou_term)
                else: # If theta is zero, OU model might not be applicable or mean is just current drift
                    drift_adjustment = 1 + metrics['drift_7days'] 
                drift_adjustment = min(max(drift_adjustment, 1.0 / config['drift_cap']), config['drift_cap']) # Cap on both sides

            funding_scale = 1.5 if pd.notna(metrics['drift_7days']) and metrics['drift_7days'] < 0 else 1.0
            total_funding_impact = funding_rate_daily_actual * min(time_days_base, config['funding_cap_days']) * funding_scale
            funding_adjustment = max(1 - total_funding_impact, 0.1) # Ensure it doesn't go to zero or negative
            
            adjusted_time = time_days_base * drift_adjustment * funding_adjustment
            adjusted_matrix[vol][lev] = max(adjusted_time, 0.01) # Minimum time of 0.01 days
            
    return adjusted_matrix, vol_levels, leverages

def find_ideal_leverage(adjusted_matrix, metrics, config):
    """Finds the ideal leverage for a target trade duration."""
    target_trade_days = config['target_trade_days']
    vol_actual_pct = metrics['actual_volatility'] * 100
    
    # Find the volatility key in the matrix closest to the actual volatility
    if not adjusted_matrix: return None, float('inf')
    vol_key = min(adjusted_matrix.keys(), key=lambda x: abs(x - vol_actual_pct))
    
    ideal_leverage = None
    min_margin_of_safety_days = -float('inf') # We want to maximize positive margin

    if vol_key not in adjusted_matrix: return None, float('inf')

    for lev, time_to_liq_days in adjusted_matrix[vol_key].items():
        if pd.isna(time_to_liq_days): continue # Skip if NaN

        margin_of_safety = time_to_liq_days - target_trade_days
        
        if margin_of_safety >= 0: # Only consider leverages that meet the target duration
            if ideal_leverage is None or lev > ideal_leverage : # Prefer higher leverage if it meets the criteria
                ideal_leverage = lev
                min_margin_of_safety_days = margin_of_safety
            # If same leverage, pick one with better margin (should not happen with this loop structure)
            # If multiple leverages give positive margin, pick the highest leverage
            
    return ideal_leverage, min_margin_of_safety_days if ideal_leverage is not None else -float('inf')


def plot_liquidation_heatmap(matrix_data, vol_levels, leverages):
    """Creates the Matplotlib heatmap."""
    if not matrix_data or not vol_levels.size or not leverages.size:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not enough data for heatmap.", ha='center', va='center')
        return fig

    heatmap_data_list = []
    for vol in vol_levels:
        row = []
        for lev in leverages:
            row.append(matrix_data.get(vol, {}).get(lev, np.nan)) # Use np.nan for missing
        heatmap_data_list.append(row)
    
    heatmap_data = np.array(heatmap_data_list)

    if np.all(np.isnan(heatmap_data)): # If all data is NaN
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "All heatmap values are NaN.", ha='center', va='center')
        return fig

    vol_labels = [f"{vol:.1f}%" for vol in vol_levels] # Adjusted formatting
    lev_labels = [f"{lev}x" for lev in leverages]
    
    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = sns.color_palette("viridis_r", as_cmap=True) # Reversed Viridis: higher is "better" (longer time)
    
    # Handle cases where all values are very small or very large for LogNorm
    vmin_data = np.nanmin(heatmap_data[heatmap_data > 0]) if np.any(heatmap_data > 0) else 0.1
    vmax_data = np.nanmax(heatmap_data)
    if pd.isna(vmin_data) or pd.isna(vmax_data) or vmin_data >= vmax_data:
        norm = None # Use default linear norm
    else:
        norm = LogNorm(vmin=max(0.01, vmin_data), vmax=vmax_data) # Ensure vmin > 0 for LogNorm

    sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap=cmap, # Adjusted formatting
                xticklabels=lev_labels, yticklabels=vol_labels,
                norm=norm,
                cbar_kws={'label': 'Expected Days to Liquidation (Log Scale if applicable)'},
                ax=ax, annot_kws={"size": 8}) # Smaller annotation font
    
    ax.set_title("Expected Time to Liquidation (Days) - Adjusted for Drift & Funding", fontsize=16)
    ax.set_xlabel("Leverage", fontsize=12)
    ax.set_ylabel("Annualized Volatility (%)", fontsize=12)
    plt.tight_layout()
    return fig

# --- Streamlit UI ---

st.title("Leveraged Futures Liquidation Time Analyzer (Thalex Funding)")

with st.sidebar:
    st.header("Instrument Selection")
    # Map display names to CCXT pair and Thalex instrument name
    pair_mapping = {
        "BTC Perpetual (Kraken Futures / Thalex)": ("BTC/USD:USD", "BTC-PERPETUAL"),
        "ETH Perpetual (Kraken Futures / Thalex)": ("ETH/USD:USD", "ETH-PERPETUAL"),
    }
    selected_display_pair = st.selectbox(
        "Select Trading Pair",
        list(pair_mapping.keys()),
        help="Select the perpetual futures contract to analyze. OHLCV from Kraken Futures, Funding from Thalex."
    )
    selected_ccxt_pair, selected_thalex_instrument = pair_mapping[selected_display_pair]

    st.header("Model Configuration")
    with st.expander("Adjust Model Parameters", expanded=False):
        config_drift_cap = st.slider("Drift Cap Factor", 1.0, 3.0, 1.5, 0.1, help="Maximum adjustment factor from the drift model (e.g., 1.5 means drift can at most increase/decrease time by 50%).")
        config_funding_cap_days = st.slider("Funding Cap (Days)", 1, 90, 30, 1, help="Maximum number of days the funding rate impacts the calculation.")
        config_target_trade_days = st.number_input("Target Trade Duration (Days)", 1, 30, 3, 1, help="The desired minimum holding period for which to find the ideal leverage.") # Changed default
        config_max_volatility_cap = st.slider("Max Volatility Cap (%)", 50.0, 300.0, 150.0, 10.0, help="The highest historical volatility to consider in the model.")
        config_vol_jump_factor = st.slider("Volatility Jump Factor", 1.0, 2.0, 1.2, 0.05, help="A safety factor to account for sudden price jumps not captured in standard deviation.") # Adjusted range

    calculate_button = st.button("▶️ Run Analysis", type="primary", use_container_width=True)

if calculate_button:
    CONFIG = {
        'drift_cap': config_drift_cap,
        'funding_cap_days': config_funding_cap_days,
        'target_trade_days': config_target_trade_days,
        'max_volatility_cap': config_max_volatility_cap / 100.0, # Convert to decimal
        'vol_jump_factor': config_vol_jump_factor,
    }

    with st.spinner(f"Fetching data and running analysis for {selected_display_pair}..."):
        raw_data = fetch_data(selected_ccxt_pair, selected_thalex_instrument)
        if raw_data is None:
            st.error("Failed to fetch necessary data. Please check logs or try again.")
            st.stop()
            
        metrics, error_msg = process_data_and_calculate_metrics(raw_data)
        if error_msg:
            st.error(f"Data Processing Error: {error_msg}")
            st.stop()
        if metrics is None:
            st.error("Failed to calculate metrics from the data.")
            st.stop()

        st.subheader("Live Market Conditions")
        
        # Determine funding rate for daily calculation
        # Priority: 1. Thalex average_funding_rate_24h (if not NaN)
        #           2. Thalex funding_rate_interval (assuming 3 intervals per day for 8h period)
        
        thalex_funding_rate_to_use_daily = np.nan
        funding_source_note = ""

        if pd.notna(raw_data.get("average_funding_rate_24h")):
            thalex_funding_rate_to_use_daily = raw_data["average_funding_rate_24h"]
            funding_source_note = "(Using Thalex 24h Avg Rate)"
            logging.info(f"Using Thalex average_funding_rate_24h: {thalex_funding_rate_to_use_daily}")
        elif pd.notna(raw_data.get("funding_rate_interval")):
            # Assume 8-hour funding periods if not specified, so 3 periods per day
            # Thalex `funding_rate` is a rate for the interval.
            # Example: if funding_rate is 0.0001 (for 0.01%), daily rate is 0.0001 * 3.
            num_funding_periods_per_day = 3 # Common assumption (e.g., 8-hour periods)
            thalex_funding_rate_to_use_daily = raw_data['funding_rate_interval'] * num_funding_periods_per_day
            funding_source_note = f"(Using Thalex Interval Rate x {num_funding_periods_per_day} periods/day)"
            logging.info(f"Using Thalex funding_rate_interval: {raw_data['funding_rate_interval']}, daily: {thalex_funding_rate_to_use_daily}")
        else:
            st.warning("Thalex funding rate data not available. Funding impact will be zero.")
            thalex_funding_rate_to_use_daily = 0.0
            funding_source_note = "(Thalex Funding Data N/A)"

        col1, col2, col3 = st.columns(3)
        col1.metric("Thalex Mark Price", f"${raw_data['mark_price']:,.2f}")
        col2.metric(f"Est. Daily Funding {funding_source_note}", f"{thalex_funding_rate_to_use_daily:.4%}", 
                    help="Positive means longs pay shorts. Based on Thalex data. Daily rate can be from 24h average or interval rate.")
        col3.metric("Current Ann. Volatility", f"{metrics['actual_volatility'] * 100:.2f}%", 
                    help="Based on daily Kraken Futures OHLCV price changes over the last 30 days.")
        
        st.subheader("Liquidation Time Heatmap")
        adjusted_matrix, vol_levels, leverages = build_liquidation_matrix(metrics, CONFIG, thalex_funding_rate_to_use_daily)
        if not adjusted_matrix:
            st.warning("Could not generate liquidation matrix. Insufficient data or metrics.")
        else:
            fig = plot_liquidation_heatmap(adjusted_matrix, vol_levels, leverages)
            st.pyplot(fig)
        
        st.subheader("Recommendation")
        ideal_lev, safety_margin_days = find_ideal_leverage(adjusted_matrix, metrics, CONFIG)
        
        if ideal_lev is not None:
            st.success(f"**Ideal Max Leverage for a {CONFIG['target_trade_days']}-Day Trade Horizon: {ideal_lev}x**")
            if safety_margin_days >=0:
                st.write(f"This leverage provides an estimated safety margin of **{safety_margin_days:.2f} days** beyond your target duration at current volatility ({metrics['actual_volatility']*100:.1f}%).")
            else:
                 st.write(f"However, even at {ideal_lev}x, the estimated time to liquidation is {CONFIG['target_trade_days'] + safety_margin_days:.2f} days, which is less than your target. Consider lower leverage or shorter horizon.")

        else:
            st.warning(f"No suitable leverage (10x-100x) found that provides an estimated holding time of at least {CONFIG['target_trade_days']} days under current conditions. The market may be too volatile, or consider a shorter trade horizon or lower leverage than 10x.")
            
        with st.expander("Advanced Model Details & Statistics"):
            st.write("**Ornstein-Uhlenbeck (OU) Mean-Reversion Model (on daily log returns)**")
            st.write(f"- **Theta (θ):** {metrics['ou_theta']:.4f} (Speed of reversion. Higher is faster.)")
            st.write(f"- **Mu (μ):** {metrics['ou_mu']:.6f} (Long-term mean of daily log returns.)")
            st.write(f"- **Recent 7-day Drift Factor (annualized estimate):** {metrics['drift_7days'] * 365:.2%}")
            
            st.write("**Stationarity & Autocorrelation (of daily log returns)**")
            st.write(f"- **ADF Test Statistic:** {metrics['adf_statistic']:.4f}")
            st.write(f"- **ADF p-value:** {metrics['adf_p_value']:.4f} " +
                     ("(Suggests stationarity, p < 0.05)" if pd.notna(metrics['adf_p_value']) and metrics['adf_p_value'] < 0.05 else "(Fails to reject non-stationarity, p >= 0.05 or N/A)"))
            st.write(f"- **Autocorrelation (Lag 1):** {metrics['autocorr_lag1']:.4f} (Negative values suggest mean reversion.)")
            
            st.write("**Volatility Environment (based on Kraken Futures OHLCV)**")
            st.write(f"- **Max 30-Day Rolling Volatility (Last Year):** {metrics['max_volatility']*100:.2f}%")

else:
    st.info("⬅️ Adjust parameters in the sidebar and click **Run Analysis** to generate the liquidation model.")
