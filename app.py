import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

# 网页基础设置
st.set_page_config(page_title="股票历史市盈率分位查询", layout="wide")
st.title("📈 股票历史市盈率 (PE TTM) 分位查询")
st.caption("数据来源：Yahoo Finance | 支持美股（如 AAPL、GOOG）及港股（如 0700.HK）")

# 侧边栏：用户输入股票代码
with st.sidebar:
    ticker_input = st.text_input("输入股票代码", value="AAPL").strip().upper()
    years = st.slider("回溯年限（年）", min_value=1, max_value=5, value=3)
    run_btn = st.button("开始查询", type="primary")

@st.cache_data(ttl=3600)
def get_pe_data(symbol, period_years):
    stock = yf.Ticker(symbol)
    
    # 1. 获取历史每日收盘价并统一日期格式
    hist = stock.history(period=f"{period_years}y")
    if hist.empty:
        return None, "未找到该股票的历史行情，请检查代码是否正确。"
    
    price_df = hist[["Close"]].copy()
    price_df.index = pd.to_datetime(price_df.index).tz_localize(None).astype("datetime64[ns]")
    price_df = price_df[~price_df.index.duplicated(keep="last")].sort_index()
    
    # 2. 获取季度利润表中的每股收益 (EPS)
    q_fin = stock.quarterly_income_stmt
    if q_fin is None or q_fin.empty:
        return None, "未能获取到该股票的季度财报数据。"
    
    eps_row = None
    for key in ["Diluted EPS", "Basic EPS"]:
        if key in q_fin.index:
            eps_row = q_fin.loc[key]
            break
            
    if eps_row is None:
        return None, "财报中缺少 EPS 字段，暂无法计算历史 PE。"
    
    # 3. 计算滚动四个季度之和 (EPS TTM) 并统一日期格式
    eps_df = pd.to_numeric(eps_row, errors="coerce").dropna()
    eps_df.index = pd.to_datetime(eps_df.index).tz_localize(None).astype("datetime64[ns]")
    eps_df = eps_df[~eps_df.index.duplicated(keep="last")].sort_index()
    
    eps_ttm = eps_df.rolling(window=4).sum().dropna()
    if eps_ttm.empty:
        return None, "可用季度财报不足 4 个季度，无法计算滚动市盈率。"
    
    # 4. 按统一后的日期精度向后匹配
    eps_ttm_df = eps_ttm.to_frame(name="EPS_TTM")
    merged = pd.merge_asof(
        price_df,
        eps_ttm_df,
        left_index=True,
        right_index=True,
        direction="backward"
    ).dropna()
    
    # 5. 计算 PE 并过滤亏损或极端异常值
    merged["PE"] = merged["Close"] / merged["EPS_TTM"]
    merged = merged[(merged["PE"] > 0) & (merged["PE"] < 200)]
    
    if merged.empty:
        return None, "该时间段内公司持续亏损或 PE 数据异常。"
        
    return merged, None

# 主界面渲染
if ticker_input:
    with st.spinner(f"正在拉取 {ticker_input} 的历史行情与财报数据..."):
        df, error = get_pe_data(ticker_input, years)
        
    if error:
        st.error(error)
    else:
        current_pe = df["PE"].iloc[-1]
        percentile = (df["PE"] < current_pe).mean() * 100
        p20 = df["PE"].quantile(0.20)
        p50 = df["PE"].quantile(0.50)
        p80 = df["PE"].quantile(0.80)
        
        if percentile <= 20:
            status = "🟢 低估区间（历史底部 20% 以内）"
        elif percentile >= 80:
            status = "🔴 高估区间（历史顶部 20% 以内）"
        else:
            status = "🟡 合理区间"
            
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("当前 PE (TTM)", f"{current_pe:.2f}")
        col2.metric("历史分位数", f"{percentile:.1f}%")
        col3.metric("历史中位数 (50%)", f"{p50:.2f}")
        col4.metric("初步判断", status.split("（")[0])
        
        st.info(f"**估值结论**：{ticker_input} 当前市盈率为 **{current_pe:.2f}**，高于过去 {years} 年中 **{percentile:.1f}%** 的交易日，处于 {status}。")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df.index, y=df["PE"],
            mode="lines", name="PE (TTM)",
            line=dict(color="#1a73e8", width=2)
        ))
        
        fig.add_hline(y=p20, line_dash="dash", line_color="green", annotation_text=f"20% 低估线 ({p20:.1f})")
        fig.add_hline(y=p50, line_dash="dash", line_color="gray", annotation_text=f"50% 中位线 ({p50:.1f})")
        fig.add_hline(y=p80, line_dash="dash", line_color="red", annotation_text=f"80% 高估线 ({p80:.1f})")
        
        fig.update_layout(
            title=f"{ticker_input} 历史市盈率 (PE TTM) 走势",
            xaxis_title="日期",
            yaxis_title="市盈率 (PE)",
            hovermode="x unified",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
