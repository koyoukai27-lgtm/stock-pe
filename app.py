import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

# 网页基础设置
st.set_page_config(page_title="股票历史估值分位查询 (PE & EV/EBITDA)", layout="wide")
st.title("📈 股票历史估值分位查询：PE & EV/EBITDA")
st.caption("数据来源：Yahoo Finance | 支持美股（如 AAPL、GOOG、MSFT）及港股（如 0700.HK）")

# 侧边栏：用户输入
with st.sidebar:
    ticker_input = st.text_input("输入股票代码", value="AAPL").strip().upper()
    years = st.slider("回溯年限（年）", min_value=1, max_value=5, value=3)
    run_btn = st.button("开始查询", type="primary")


def extract_series(df, candidate_keys):
    """从财报 DataFrame 中提取第一个存在的字段，并统一为纳秒级时间索引"""
    if df is None or df.empty:
        return None
    for key in candidate_keys:
        if key in df.index:
            s = pd.to_numeric(df.loc[key], errors="coerce").dropna()
            if not s.empty:
                s.index = pd.to_datetime(s.index).tz_localize(None).astype("datetime64[ns]")
                s = s[~s.index.duplicated(keep="last")].sort_index()
                return s
    return None


@st.cache_data(ttl=3600)
def get_valuation_data(symbol, period_years):
    stock = yf.Ticker(symbol)

    # 1. 获取历史每日收盘价
    hist = stock.history(period=f"{period_years}y")
    if hist.empty:
        return None, None, "未找到该股票的历史行情，请检查代码是否正确。", None

    price_df = hist[["Close"]].copy()
    price_df.index = pd.to_datetime(price_df.index).tz_localize(None).astype("datetime64[ns]")
    price_df = price_df[~price_df.index.duplicated(keep="last")].sort_index()

    q_fin = stock.quarterly_income_stmt
    q_bs = stock.quarterly_balance_sheet

    # ==================== 模块 A：计算历史 PE (TTM) ====================
    pe_df, pe_err = None, None
    eps_s = extract_series(q_fin, ["Diluted EPS", "Basic EPS"])
    if eps_s is None:
        pe_err = "财报中缺少 EPS 字段，暂无法计算历史 PE。"
    else:
        eps_ttm = eps_s.rolling(window=4).sum().dropna()
        if eps_ttm.empty:
            pe_err = "可用季度 EPS 不足 4 个季度，无法计算滚动市盈率。"
        else:
            merged_pe = pd.merge_asof(
                price_df,
                eps_ttm.to_frame(name="EPS_TTM"),
                left_index=True,
                right_index=True,
                direction="backward"
            ).dropna()
            merged_pe["PE"] = merged_pe["Close"] / merged_pe["EPS_TTM"]
            merged_pe = merged_pe[(merged_pe["PE"] > 0) & (merged_pe["PE"] < 200)]
            if merged_pe.empty:
                pe_err = "该时间段内公司持续亏损或 PE 数据异常。"
            else:
                pe_df = merged_pe

    # ==================== 模块 B：计算历史 EV/EBITDA (TTM) ====================
    ev_df, ev_err = None, None
    ebitda_s = extract_series(q_fin, ["EBITDA", "Normalized EBITDA"])
    shares_s = extract_series(q_bs, ["Ordinary Shares Number", "Share Issued"])
    if shares_s is None:
        shares_s = extract_series(q_fin, ["Diluted Average Shares", "Basic Average Shares"])

    if ebitda_s is None:
        ev_err = "财报中缺少 EBITDA 字段（银行、保险等金融股通常不适用 EV/EBITDA）。"
    elif shares_s is None:
        ev_err = "财报中缺少总股本数据，无法估算历史企业价值 (EV)。"
    else:
        ebitda_ttm = ebitda_s.rolling(window=4).sum().dropna()
        if ebitda_ttm.empty:
            ev_err = "可用季度 EBITDA 不足 4 个季度，无法计算滚动 EV/EBITDA。"
        else:
            # 提取总债务与现金（若缺失则按 0 处理）
            debt_s = extract_series(q_bs, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
            cash_s = extract_series(
                q_bs,
                ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]
            )

            # 组装季度基础数据表
            fund_df = pd.concat(
                [
                    ebitda_ttm.rename("EBITDA_TTM"),
                    shares_s.rename("Shares"),
                ],
                axis=1
            ).sort_index().ffill()

            if debt_s is not None:
                fund_df = fund_df.join(debt_s.rename("Debt"), how="left")
                fund_df["Debt"] = fund_df["Debt"].ffill().fillna(0)
            else:
                fund_df["Debt"] = 0.0

            if cash_s is not None:
                fund_df = fund_df.join(cash_s.rename("Cash"), how="left")
                fund_df["Cash"] = fund_df["Cash"].ffill().fillna(0)
            else:
                fund_df["Cash"] = 0.0

            fund_df = fund_df.dropna(subset=["EBITDA_TTM", "Shares"])

            merged_ev = pd.merge_asof(
                price_df,
                fund_df,
                left_index=True,
                right_index=True,
                direction="backward"
            ).dropna()

            # 每日企业价值 EV = 每日市值 + 总债务 - 现金及等价物
            merged_ev["EV"] = merged_ev["Close"] * merged_ev["Shares"] + merged_ev["Debt"] - merged_ev["Cash"]
            merged_ev["EV_EBITDA"] = merged_ev["EV"] / merged_ev["EBITDA_TTM"]
            merged_ev = merged_ev[(merged_ev["EV_EBITDA"] > 0) & (merged_ev["EV_EBITDA"] < 150)]

            if merged_ev.empty:
                ev_err = "该时间段内 EBITDA 为负或 EV/EBITDA 数据异常。"
            else:
                ev_df = merged_ev

    return pe_df, ev_df, pe_err, ev_err


def get_status_label(pct):
    if pct <= 20:
        return "🟢 低估区间（底部 20%）"
    elif pct >= 80:
        return "🔴 高估区间（顶部 20%）"
    return "🟡 合理区间"


def plot_valuation_chart(df, col_name, title, y_label, line_color):
    p20 = df[col_name].quantile(0.20)
    p50 = df[col_name].quantile(0.50)
    p80 = df[col_name].quantile(0.80)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df[col_name],
        mode="lines", name=y_label,
        line=dict(color=line_color, width=2)
    ))
    fig.add_hline(y=p20, line_dash="dash", line_color="green", annotation_text=f"20% 低估线 ({p20:.1f})")
    fig.add_hline(y=p50, line_dash="dash", line_color="gray", annotation_text=f"50% 中位线 ({p50:.1f})")
    fig.add_hline(y=p80, line_dash="dash", line_color="red", annotation_text=f"80% 高估线 ({p80:.1f})")

    fig.update_layout(
        title=title,
        xaxis_title="日期",
        yaxis_title=y_label,
        hovermode="x unified",
        height=480
    )
    return fig


# 主界面渲染
if ticker_input:
    with st.spinner(f"正在拉取 {ticker_input} 的历史行情与财报数据..."):
        pe_df, ev_df, pe_err, ev_err = get_valuation_data(ticker_input, years)

    # 顶部核心指标总览（4 列并排）
    col1, col2, col3, col4 = st.columns(4)

    if pe_df is not None:
        cur_pe = pe_df["PE"].iloc[-1]
        pct_pe = (pe_df["PE"] < cur_pe).mean() * 100
        col1.metric("当前 PE (TTM)", f"{cur_pe:.2f}")
        col2.metric("PE 历史分位", f"{pct_pe:.1f}%", get_status_label(pct_pe).split("（")[0])
    else:
        col1.metric("当前 PE (TTM)", "N/A")
        col2.metric("PE 历史分位", "N/A")

    if ev_df is not None:
        cur_ev = ev_df["EV_EBITDA"].iloc[-1]
        pct_ev = (ev_df["EV_EBITDA"] < cur_ev).mean() * 100
        col3.metric("当前 EV/EBITDA", f"{cur_ev:.2f}")
        col4.metric("EV/EBITDA 历史分位", f"{pct_ev:.1f}%", get_status_label(pct_ev).split("（")[0])
    else:
        col3.metric("当前 EV/EBITDA", "N/A")
        col4.metric("EV/EBITDA 历史分位", "N/A")

    # 双标签页展示详细曲线
    tab1, tab2 = st.tabs(["📊 市盈率 (PE TTM)", "🏢 企业倍数 (EV/EBITDA)"])

    with tab1:
        if pe_err:
            st.warning(pe_err)
        else:
            p50_pe = pe_df["PE"].quantile(0.50)
            st.info(
                f"**PE 结论**：{ticker_input} 当前市盈率为 **{cur_pe:.2f}**（中位数 {p50_pe:.2f}），"
                f"高于统计区间内 **{pct_pe:.1f}%** 的交易日，处于 {get_status_label(pct_pe)}。"
            )
            fig_pe = plot_valuation_chart(
                pe_df, "PE", f"{ticker_input} 历史市盈率 (PE TTM) 走势", "PE (TTM)", "#1a73e8"
            )
            st.plotly_chart(fig_pe, use_container_width=True)

    with tab2:
        if ev_err:
            st.warning(ev_err)
        else:
            p50_ev = ev_df["EV_EBITDA"].quantile(0.50)
            st.info(
                f"**EV/EBITDA 结论**：{ticker_input} 当前企业倍数为 **{cur_ev:.2f}**（中位数 {p50_ev:.2f}），"
                f"高于统计区间内 **{pct_ev:.1f}%** 的交易日，处于 {get_status_label(pct_ev)}。"
            )
            fig_ev = plot_valuation_chart(
                ev_df, "EV_EBITDA", f"{ticker_input} 历史企业倍数 (EV/EBITDA) 走势", "EV/EBITDA", "#0f9d58"
            )
            st.plotly_chart(fig_ev, use_container_width=True)
