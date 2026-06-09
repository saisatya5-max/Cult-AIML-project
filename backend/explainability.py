def generate_stock_explanation(symbol, latest_row, feature_importances):
    """
    Generate natural language explainability text for a stock's 5-day prediction.
    """
    close = latest_row['Close']
    rsi = latest_row['RSI']
    macd_hist = latest_row['MACD_hist']
    direction = latest_row['Predicted_Direction_5d']
    prob = latest_row['Price_Increase_Probability']
    bb_upper = latest_row['BB_upper']
    bb_lower = latest_row['BB_lower']
    
    # Get top 2 features
    top_features = list(feature_importances.keys())[:2]
    top_feat_clean = [f.replace('Dist_', 'Distance to ').replace('_', ' ') for f in top_features]
    
    # Analyze technical indicators
    tech_insights = []
    
    # RSI
    if rsi > 70:
        tech_insights.append(f"the Relative Strength Index (RSI) is at {rsi:.1f}, indicating overbought conditions")
    elif rsi < 30:
        tech_insights.append(f"the Relative Strength Index (RSI) is at {rsi:.1f}, indicating oversold conditions")
    else:
        tech_insights.append(f"the RSI is neutral at {rsi:.1f}")
        
    # Bollinger Bands
    if close >= bb_upper:
        tech_insights.append("the stock is trading above its upper Bollinger Band, indicating strong upward momentum but short-term overextension")
    elif close <= bb_lower:
        tech_insights.append("the stock is trading below its lower Bollinger Band, suggesting strong selling pressure and potential oversold bounce")
        
    # MACD
    if macd_hist > 0:
        tech_insights.append("the MACD histogram is positive, showing bullish momentum")
    else:
        tech_insights.append("the MACD histogram is negative, showing bearish momentum")
        
    # Build text
    direction_text = "UPWARD" if direction == 1 else "DOWNWARD/STABLE"
    
    explanation = (
        f"**Prediction Summary:** The Stock Predictor Engine forecasts a 5-day **{direction_text}** price movement "
        f"for **{symbol}** with a confidence of **{prob:.1%}**. "
        f"This model decision is primarily driven by the **{top_feat_clean[0]}** and **{top_feat_clean[1]}** features.\n\n"
        f"**Technical Evidence:** Currently, " + ", ".join(tech_insights) + ". "
    )
    
    # Add a concluding actionable insight
    if direction == 1:
        explanation += (
            f"Given the bullish trend signals, the model expects the stock to appreciate over the next 5 days. "
            f"This presents a potential entry opportunity, especially if support levels hold."
        )
    else:
        explanation += (
            f"Due to the prevailing bearish momentum or overbought indicators, the model expects sideways or downward action. "
            f"Investors might consider waiting for a trend reversal before initiating new long positions."
        )
        
    return explanation

def generate_portfolio_explanation(profile, stats):
    """
    Generate natural language explanation for optimized portfolio weights.
    """
    ret = stats["expected_return"]
    vol = stats["volatility"]
    sharpe = stats["sharpe_ratio"]
    
    if profile == "Conservative":
        return (
            f"**Allocation Strategy:** The **Conservative Portfolio** is optimized using Markowitz Mean-Variance Optimization "
            f"to find the **Minimum Variance Portfolio**. It prioritizes extreme capital preservation by minimizing overall volatility "
            f"({vol:.2%}).\n\n"
            f"**Sector Exposure:** It achieves this by allocating heavily to low-beta, defensive sectors (such as FMCG and Pharmaceuticals) "
            f"which show low correlation to market crashes. Growth sectors are heavily capped to prevent exposure to market downturns.\n\n"
            f"**Key Metrics:** Annualized Expected Return is **{ret:.2%}**, Volatility is **{vol:.2%}**, and the Sharpe Ratio is **{sharpe:.2f}**."
        )
    elif profile == "Balanced":
        return (
            f"**Allocation Strategy:** The **Balanced Portfolio** is designed to achieve the **Maximum Sharpe Ratio**. "
            f"It dynamically balances risk and return, attempting to squeeze the highest possible excess return per unit of portfolio volatility.\n\n"
            f"**Sector Exposure:** It diversifies weight across growth sectors (Information Technology), cyclical sectors (Banking, Energy), "
            f"and defensive sectors. This protects the portfolio from sector-specific shocks while maintaining exposure to market run-ups.\n\n"
            f"**Key Metrics:** Annualized Expected Return is **{ret:.2%}**, Volatility is **{vol:.2%}**, and the Sharpe Ratio is **{sharpe:.2f}**."
        )
    elif profile == "Aggressive":
        return (
            f"**Allocation Strategy:** The **Aggressive Portfolio** optimizes expected returns by maximizing portfolio utility "
            f"under a low risk-aversion penalty. It accepts higher levels of volatility ({vol:.2%}) in exchange for seeking "
            f"maximum capital appreciation.\n\n"
            f"**Sector Exposure:** It allocates heavily to high-growth, high-momentum stocks and sectors (such as Information Technology "
            f"and high-beta Banking). Defensive positions are minimized or omitted entirely.\n\n"
            f"**Key Metrics:** Annualized Expected Return is **{ret:.2%}**, Volatility is **{vol:.2%}**, and the Sharpe Ratio is **{sharpe:.2f}**."
        )
    else:
        return "Unknown investor profile."
