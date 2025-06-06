import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from scipy.stats import linregress
from statsmodels.tsa.stattools import acf, adfuller

# --- Page Configuration ---
st.set_page_config(
    page_title="Leverage Liquidation Time Analyzer",
    page_icon="⏳",
    layout="wide",
)

# --- Core Logic Functions ---

@st.cache_data(ttl=300)  # Cache data for 5 minutes
def fetch_data(pair: str):
    """Fetches all required live and historical data from the exchange."""
    try:
        exchange = ccxt.krakenfutures({'enableRateLimit': True})
        
        # 1. Fetch live market data
        ticker = exchange.fetch_ticker(pair)
        mark_price = float(ticker['info']['markPrice'])
        
        funding_info = exchange.fetch_funding_rate(pair)
        funding_rate = float(funding_info['fundingRate'])
        
        # 2. Fetch historical data
        ohlcv_30d = exchange.fetch_ohlcv(pair, timeframe='1d', limit=30)
        ohlcv_365d = exchange.fetch_ohlcv(pair, timeframe='1d', limit=365)
        
        return {
            "mark_price": mark_price,
            "funding_rate": funding_rate,
            "ohlcv_30d": ohlcv_30d,
            "ohlcv_365d": ohlcv_365d
        }
    except Exception as e:
        st.error(f"Error fetching data for {pair}: {e}")
        return None

def process_data_and_calculate_metrics(data):
    """Processes raw data to calculate volatility, drift, and OU parameters."""
    try:
        # Process 30-day data for current volatility
        prices_30d = [float(candle[4]) for candle in data['ohlcv_30d'] if float(candle[4]) > 0]
        if len(prices_30d) < 2:
            return None, "Insufficient valid price data (last 30 days) for volatility calculation."
        daily_pct_changes = [(prices_30d[i] - prices_30d[i-1]) / prices_30d[i-1] for i in range(1, len(prices_30d))]
        actual_volatility = np.std(daily_pct_changes) * np.sqrt(365)

        # Process 365-day data for drift and max volatility
        prices_365d = [float(candle[4]) for candle in data['ohlcv_365d'] if float(candle[4]) > 0]
        if len(prices_365d) < 30:
            return None, "Insufficient valid price data (last 365 days) for drift/max_vol analysis."
        
        # Calculate rolling max volatility
        rolling_volatilities = []
        window = 30
        for i in range(len(prices_365d) - window + 1):
            window_prices = prices_365d[i:i + window]
            window_pct_changes = [(window_prices[j] - window_prices[j-1]) / window_prices[j-1] for j in range(1, len(window_prices))]
            window_vol = np.std(window_pct_changes) * np.sqrt(365)
            rolling_volatilities.append(window_vol)
        max_volatility = max(rolling_volatilities) if rolling_volatilities else 0

        # Fit Ornstein-Uhlenbeck model for drift
        log_returns = np.diff(np.log(prices_365d))
        x_t = log_returns[:-1]
        x_t1 = log_returns[1:]
        delta_x = x_t1 - x_t
        slope, intercept, _, _, _ = linregress(x_t, delta_x)
        theta = -slope / 1.0  # dt = 1 day
        mu = intercept / (theta * 1.0)
        
        # Calculate recent drift
        prices_last_7_days = prices_365d[-7:]
        returns_last_7_days = np.diff(np.log(prices_last_7_days))
        drift_7days = np.sum(returns_last_7_days) * 0.5  # Assume 50% mean reversion

        # Statistical tests
        autocorr = acf(log_returns, nlags=1, fft=False)[1]
        adf_result = adfuller(log_returns)
        
        return {
            "actual_volatility": actual_volatility,
            "max_volatility": max_volatility,
            "ou_theta": theta,
            "ou_mu": mu,
            "drift_7days": drift_7days,
            "autocorr_lag1": autocorr,
            "adf_statistic": adf_result[0],
            "adf_p_value": adf_result[1],
        }, None

    except Exception as e:
        return None, f"An error occurred during data processing: {e}"

def build_liquidation_matrix(metrics, config, funding_rate_daily):
    """Builds the final adjusted liquidation time matrix."""
    max_vol_capped = min(metrics['max_volatility'], config['max_volatility_cap'])
    max_vol_for_graph = round(max_vol_capped * config['vol_jump_factor'] * 100, 2)
    
    vol_levels = np.arange(20, max_vol_for_graph + 10, 10)
    vol_levels = np.unique(np.append(vol_levels, metrics['actual_volatility'] * 100))
    vol_levels.sort()
    leverages = np.arange(10, 101, 10)
    
    adjusted_matrix = {}
    for vol in vol_levels:
        adjusted_matrix[vol] = {}
        for lev in leverages:
            # Base time calculation
            distance = 1 / lev
            vol_decimal = (vol / 100)
            time_years_base = (distance / vol_decimal) ** 2
            time_days_base = time_years_base * 365
            
            # OU drift adjustment
            drift_adjustment = 1 + (metrics['ou_mu'] + (metrics['drift_7days'] - metrics['ou_mu']) * np.exp(-metrics['ou_theta'] * time_years_base))
            drift_adjustment = min(drift_adjustment, config['drift_cap'])
            
            # Funding adjustment
            funding_scale = 1.5 if metrics['drift_7days'] < 0 else 1.0
            total_funding_impact = funding_rate_daily * min(time_days_base, config['funding_cap_days']) * funding_scale
            funding_adjustment = max(1 - total_funding_impact, 0.1)
            
            # Final adjusted time
            adjusted_time = time_days_base * drift_adjustment * funding_adjustment
            adjusted_matrix[vol][lev] = max(adjusted_time, 0.01)
            
    return adjusted_matrix, vol_levels, leverages

def find_ideal_leverage(adjusted_matrix, metrics, config):
    """Finds the ideal leverage for a target trade duration."""
    target_trade_days = config['target_trade_days']
    vol_actual_pct = metrics['actual_volatility'] * 100
    
    vol_key = min(adjusted_matrix.keys(), key=lambda x: abs(x - vol_actual_pct))
    
    ideal_leverage = None
    min_margin = float('inf')

    for lev, time in adjusted_matrix[vol_key].items():
        if time > target_trade_days:
            margin = time - target_trade_days
            if margin < min_margin:
                min_margin = margin
                ideal_leverage = lev
                
    return ideal_leverage, min_margin

def plot_liquidation_heatmap(matrix_data, vol_levels, leverages):
    """Creates the Matplotlib heatmap."""
    heatmap_data = np.array([[matrix_data[vol][lev] for lev in leverages] for vol in vol_levels])
    vol_labels = [f"{vol:.2f}%" for vol in vol_levels]
    lev_labels = [f"{lev}x" for lev in leverages]
    
    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = sns.color_palette("viridis", as_cmap=True)
    
    sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap=cmap,
                xticklabels=lev_labels, yticklabels=vol_labels,
                norm=LogNorm(vmin=max(0.1, heatmap_data.min()), vmax=heatmap_data.max()),
                cbar_kws={'label': 'Expected Days to Liquidation (Log Scale)'},
                ax=ax)
    
    ax.set_title("Expected Time to Liquidation (Days) - Adjusted for Drift & Funding", fontsize=16)
    ax.set_xlabel("Leverage", fontsize=12)
    ax.set_ylabel("Annualized Volatility (%)", fontsize=12)
    return fig

# --- Streamlit UI ---

st.title("Leveraged Futures Liquidation Time Analyzer")

# --- Sidebar Inputs ---
with st.sidebar:
    st.header("Instrument Selection")
    selected_pair = st.selectbox(
        "Select Trading Pair",
        ('BTC/USD:USD', 'ETH/USD:USD'),
        help="Select the perpetual futures contract to analyze."
    )

    st.header("Model Configuration")
    with st.expander("Adjust Model Parameters", expanded=False):
        config_drift_cap = st.slider("Drift Cap Factor", 1.0, 3.0, 2.0, 0.1, help="Maximum adjustment factor from the drift model.")
        config_funding_cap_days = st.slider("Funding Cap (Days)", 1, 90, 30, 1, help="Maximum number of days the funding rate impacts the calculation.")
        config_target_trade_days = st.number_input("Target Trade Duration (Days)", 1, 30, 2, 1, help="The desired minimum holding period for which to find the ideal leverage.")
        config_max_volatility_cap = st.slider("Max Volatility Cap (%)", 100.0, 300.0, 200.0, 10.0, help="The highest historical volatility to consider in the model.")
        config_vol_jump_factor = st.slider("Volatility Jump Factor", 1.0, 1.5, 1.2, 0.05, help="A safety factor to account for sudden price jumps not captured in standard deviation.")

    calculate_button = st.button("▶️ Run Analysis", type="primary")

# --- Main Page Logic ---
if calculate_button:
    # Update config from sidebar inputs
    CONFIG = {
        'drift_cap': config_drift_cap,
        'funding_cap_days': config_funding_cap_days,
        'target_trade_days': config_target_trade_days,
        'max_volatility_cap': config_max_volatility_cap / 100.0,
        'vol_jump_factor': config_vol_jump_factor,
    }

    with st.spinner(f"Fetching data and running analysis for {selected_pair}..."):
        # 1. Fetch data
        raw_data = fetch_data(selected_pair)
        if raw_data is None:
            st.stop()
            
        # 2. Process and calculate metrics
        metrics, error_msg = process_data_and_calculate_metrics(raw_data)
        if error_msg:
            st.error(error_msg)
            st.stop()

        # 3. Display Key Live Metrics
        st.subheader("Live Market Conditions")
        funding_rate_daily = (raw_data['funding_rate'] / raw_data['mark_price']) * 24
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Mark Price", f"${raw_data['mark_price']:,.2f}")
        col2.metric("Daily Funding Rate", f"{funding_rate_daily:.4%}", help="A positive rate means longs pay shorts. A negative rate means shorts pay longs.")
        col3.metric("Current Ann. Volatility", f"{metrics['actual_volatility'] * 100:.2f}%", help="Based on daily price changes over the last 30 days.")
        
        # 4. Build Matrix and Plot Heatmap
        st.subheader("Liquidation Time Heatmap")
        adjusted_matrix, vol_levels, leverages = build_liquidation_matrix(metrics, CONFIG, funding_rate_daily)
        fig = plot_liquidation_heatmap(adjusted_matrix, vol_levels, leverages)
        st.pyplot(fig)
        
        # 5. Find and Display Ideal Leverage
        st.subheader("Recommendation")
        ideal_lev, safety_margin = find_ideal_leverage(adjusted_matrix, metrics, CONFIG)
        
        if ideal_lev:
            st.success(f"**Ideal Leverage for a {CONFIG['target_trade_days']}-Day Trade: {ideal_lev}x**")
            st.write(f"This leverage provides an estimated safety margin of **{safety_margin:.2f} days** beyond your target duration at current volatility levels.")
        else:
            st.warning(f"No suitable leverage found that provides a holding time of at least {CONFIG['target_trade_days']} days under current conditions. The market may be too volatile for the specified leverage range.")
            
        # 6. Display Advanced Details
        with st.expander("Advanced Model Details & Statistics"):
            st.write("**Ornstein-Uhlenbeck (OU) Mean-Reversion Model**")
            st.write(f"- **Theta (θ):** {metrics['ou_theta']:.4f} (Speed of reversion to the mean. Higher is faster.)")
            st.write(f"- **Mu (μ):** {metrics['ou_mu']:.6f} (Long-term mean of daily log returns.)")
            
            st.write("**Stationarity & Autocorrelation**")
            st.write(f"- **ADF Test Statistic:** {metrics['adf_statistic']:.4f}")
            st.write(f"- **ADF p-value:** {metrics['adf_p_value']:.4f} " +
                     ("(Suggests stationarity, p < 0.05)" if metrics['adf_p_value'] < 0.05 else "(Fails to reject non-stationarity, p >= 0.05)"))
            st.write(f"- **Autocorrelation (Lag 1):** {metrics['autocorr_lag1']:.4f} (Negative values suggest mean reversion.)")
            
            st.write("**Volatility Environment**")
            st.write(f"- **Max 30-Day Rolling Volatility (Last Year):** {metrics['max_volatility']*100:.2f}%")

else:
    st.info("⬅️ Adjust parameters in the sidebar and click **Run Analysis** to generate the liquidation model.")
