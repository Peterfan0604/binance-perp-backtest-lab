# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from qr_data import rsi, ema, sma, roc, supertrend_dir, cross_up, cross_dn


def EMPTY(df):
    return pd.Series(False, index=df.index)


def s_wick_rsi(df, wick_min=0.5, rsi_max=30):
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    lw = (np.minimum(df["open"], df["close"]) - df["low"]) / rng
    r = rsi(df["close"])
    long = (lw >= wick_min) & (r < rsi_max)
    return long.fillna(False), EMPTY(df)


def s_rsi2(df, rsi_buy=10, trend_len=200):
    r = rsi(df["close"], 2)
    m = sma(df["close"], trend_len)
    long = (df["close"] > m) & (r < rsi_buy)
    short = (df["close"] < m) & (r > 100 - rsi_buy)
    return long.fillna(False), short.fillna(False)


def s_bbands(df, bb_n=20, bb_k=2.0):
    m = sma(df["close"], bb_n)
    sd = df["close"].rolling(bb_n, min_periods=max(2, bb_n // 2)).std()
    long = df["close"] < (m - bb_k * sd)
    short = df["close"] > (m + bb_k * sd)
    return long.fillna(False), short.fillna(False)


def s_ema_cross(df, fast=20, slow=60):
    ef, es = ema(df["close"], fast), ema(df["close"], slow)
    return cross_up(ef, es).fillna(False), cross_dn(ef, es).fillna(False)


def s_donchian(df, dc_n=20):
    hh = df["high"].rolling(dc_n).max().shift(1)
    ll = df["low"].rolling(dc_n).min().shift(1)
    long = df["close"] > hh
    short = df["close"] < ll
    return long.fillna(False), short.fillna(False)


def s_supertrend(df, st_n=10, st_mult=3.0):
    d = supertrend_dir(df, st_n, st_mult)
    long = (d > 0) & (d.shift(1) <= 0)
    short = (d < 0) & (d.shift(1) >= 0)
    return long.fillna(False), short.fillna(False)


def s_roc_mom(df, roc_n=12, roc_thr=0.03):
    r = roc(df["close"], roc_n)
    return (r > roc_thr).fillna(False), (r < -roc_thr).fillna(False)


def s_squeeze(df, bb_n=20, bb_k=2.0, sq_look=50):
    m = sma(df["close"], bb_n)
    sd = df["close"].rolling(bb_n, min_periods=max(2, bb_n // 2)).std()
    upper, lower = m + bb_k * sd, m - bb_k * sd
    bw = (upper - lower) / m
    squeeze_prev = (bw.shift(1) <= bw.rolling(sq_look).min().shift(1) * 1.05)
    long = squeeze_prev & (df["close"] > upper)
    short = squeeze_prev & (df["close"] < lower)
    return long.fillna(False), short.fillna(False)


def s_funding_fade(df, fund_thr=0.0003):
    if "funding" not in df or df["funding"].isna().all():
        return EMPTY(df), EMPTY(df)
    f = df["funding"]
    return (f <= -fund_thr).fillna(False), (f >= fund_thr).fillna(False)


def s_funding_trend(df, fund_thr=0.0002, ema_len=100):
    if "funding" not in df or df["funding"].isna().all():
        return EMPTY(df), EMPTY(df)
    e = ema(df["close"], ema_len)
    f = df["funding"]
    long = (f <= -fund_thr) & (df["close"] > e)
    short = (f >= fund_thr) & (df["close"] < e)
    return long.fillna(False), short.fillna(False)


ASSET_CLASSES = ("metal", "energy", "equity", "crypto")
_ALL_CLASSES = list(ASSET_CLASSES)

_QUOTE_SUFFIXES = ("USDT", "USDC", "BUSD", "FDUSD", "USD")
_METAL_BASES = {"XAU", "XAG", "XPT", "XPD", "COPPER"}
_ENERGY_BASES = {"CL", "BZ", "NATGAS", "NG"}
_CRYPTO_BASES = {"BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH",
                 "DOT", "TRX", "SUI", "TON", "PEPE", "SHIB", "WIF", "NEAR", "APT", "ARB", "OP"}


def _base_asset(symbol):
    s = str(symbol or "").upper().strip()
    for q in _QUOTE_SUFFIXES:
        if s.endswith(q) and len(s) > len(q):
            s = s[:-len(q)]
            break
    while s.startswith("1000") and len(s) > 4:
        s = s[4:]
    return s


def asset_class_of(symbol):
    b = _base_asset(symbol)
    if b in _METAL_BASES:
        return "metal"
    if b in _ENERGY_BASES:
        return "energy"
    if b in _CRYPTO_BASES:
        return "crypto"
    return "equity"


def applicable(name, symbol, spec=None):
    if spec is None:
        spec = STRATEGIES.get(name)
    if spec is None:
        return False
    classes = spec.get("asset_classes")
    if classes is None:
        return True
    return asset_class_of(symbol) in set(classes)


STRATEGIES = {
    "wick_rsi":      dict(fn=s_wick_rsi,      family="均值回歸",
                          grid=dict(wick_min=[0.4, 0.5, 0.6], rsi_max=[25, 30, 35],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0]),
                          hypothesis="長下引線加 RSI 超賣代表盤中恐慌拋售已被承接、賣壓耗竭,短線超跌後價格傾向回到前一區間;只做多是因為逢低承接的買盤(實體需求、避險資金)在多數資產上比追空方持久。",
                          expected_regime="區間震盪、波動中等且無單邊趨勢的市況;貴金屬/能源在無宏觀事件日的盤整段。",
                          failure_regime="單邊下跌趨勢日(每次超賣都是新低)、宏觀數據/庫存/地緣衝擊造成的跳空,以及流動性薄時引線本身只是雜訊。",
                          asset_classes=_ALL_CLASSES),
    "rsi2":          dict(fn=s_rsi2,          family="均值回歸",
                          grid=dict(rsi_buy=[5, 10, 15], trend_len=[100, 200],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0]),
                          hypothesis="順大勢抓短線回檔:中期趨勢由宏觀與資金流主導不易瞬間反轉,而 2 期 RSI 極端值反映短線過度反應,兩者相加就是趨勢中的回歸段。",
                          expected_regime="有明確中期趨勢但短線常回檔的鋸齒式趨勢市。",
                          failure_regime="趨勢反轉初期(回檔不再回歸而轉為新趨勢)、無趨勢的長期橫盤(均線濾網失真、多空訊號互相抵銷)。",
                          asset_classes=_ALL_CLASSES),
    "bbands":        dict(fn=s_bbands,        family="均值回歸",
                          grid=dict(bb_n=[20, 30], bb_k=[2.0, 2.5, 3.0],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0]),
                          hypothesis="收盤衝出 k 倍標準差通道代表短線偏離統計均值;貴金屬與能源的均值回歸來自實體市場的錨定——現貨與期貨的基差套利、央行/ETF/煉廠的實體需求與做市商庫存回補,偏離後傾向被拉回。",
                          expected_regime="沒有新資訊的區間盤整、波動率穩定(通道寬度平穩)的市況。",
                          failure_regime="趨勢日與波動率擴張日(突破通道後繼續走、通道本身跟著移動),以及宏觀數據、OPEC/庫存、央行政策造成的結構性重定價。",
                          asset_classes=_ALL_CLASSES),
    "ema_cross":     dict(fn=s_ema_cross,     family="趨勢",
                          grid=dict(fast=[10, 20], slow=[50, 100, 200],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0]),
                          hypothesis="快慢均線交叉代表中短期動能翻轉;趨勢延續的經濟基礎是資訊在市場中逐步擴散與資金流的慣性(機構分批建倉、趨勢跟隨資金),方向確立後價格會持續一段時間。",
                          expected_regime="波動率上升、宏觀主題明確(利率預期、通膨、供給衝擊)的單邊趨勢段。",
                          failure_regime="橫盤鋸齒市(交叉反覆、每次都被停損)與低波動盤整期。",
                          asset_classes=_ALL_CLASSES),
    "donchian":      dict(fn=s_donchian,      family="趨勢",
                          grid=dict(dc_n=[20, 40, 55],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0]),
                          hypothesis="突破 N 根高低點代表價格離開前一均衡區間,背後是新資訊或新資金流入,趨勢跟隨資金會強化方向(海龜法則的實證基礎);ATR 停損限制假突破的損失。",
                          expected_regime="趨勢明確且波動擴張的市況;貴金屬/能源在宏觀轉折或供給事件後的單邊段。",
                          failure_regime="區間震盪的假突破市(突破後立即回到區間內)、成交清淡時的插針式突破。",
                          asset_classes=_ALL_CLASSES),
    "supertrend":    dict(fn=s_supertrend,    family="趨勢",
                          grid=dict(st_n=[10, 14], st_mult=[2.0, 3.0],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0]),
                          hypothesis="以 ATR 為單位的趨勢翻轉線在方向確立後跟隨、只在翻轉時進場:同樣依賴資金流慣性與資訊逐步擴散,波動率自適應的停損讓持倉吃到趨勢段而不被正常回檔掃出。",
                          expected_regime="單邊趨勢且波動率中高的市況。",
                          failure_regime="橫盤鋸齒(頻繁翻轉、連續小虧)、突發跳空使 ATR 停損失效。",
                          asset_classes=_ALL_CLASSES),
    "roc_mom":       dict(fn=s_roc_mom,       family="動能",
                          grid=dict(roc_n=[6, 12, 24], roc_thr=[0.02, 0.04, 0.06],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0]),
                          hypothesis="近 N 根漲跌幅超過門檻後短期續行:動能效應來自投資人對新資訊反應不足與追價資金的正回饋;時間停損限制動能衰竭後的回吐。",
                          expected_regime="資訊驅動的單邊行情(宏觀數據、供需衝擊)與資金持續流入期。",
                          failure_regime="均值回歸主導的區間市(追高殺低被反打)與動能反轉日(momentum crash)。",
                          asset_classes=_ALL_CLASSES),
    "squeeze":       dict(fn=s_squeeze,       family="波動率",
                          grid=dict(bb_n=[20], bb_k=[2.0], sq_look=[40, 60],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0, 3.0]),
                          hypothesis="布林帶寬收到極窄代表波動率被壓縮(市場在等資訊);波動率具叢聚與均值回歸特性,壓縮後多半伴隨擴張,跟進突破方向吃擴張段。",
                          expected_regime="重大事件(數據、央行會議、庫存週報)前的盤整壓縮期,隨後出現方向性突破。",
                          failure_regime="擴張方向反覆(先上破再下破的假突破)、低波動長期持續而突破始終不成。",
                          asset_classes=_ALL_CLASSES),
    "funding_fade":  dict(fn=s_funding_fade,  family="資金費",
                          grid=dict(fund_thr=[0.0002, 0.0004, 0.0007],
                                    atr_mult=[1.5, 2.5], rr=[1.0, 1.5, 2.0]),
                          hypothesis="永續資金費率極端反映多空部位擁擠(一方付費給另一方),反向進場既收資金費又吃擁擠平倉;此機制只在加密永續成立——TradFi 永續(黃金/原油/股票)的費率由指數價與標記價的價差決定、持倉方多為套利與避險而非投機擁擠,費率極端不帶方向資訊。",
                          expected_regime="加密市場槓桿投機過熱(費率極端且持續)、隨後去槓桿的市況。",
                          failure_regime="強趨勢中費率持續極端(逆勢被碾壓);TradFi 永續(費率機制不同,無擁擠訊號)一律不適用。",
                          asset_classes=["crypto"]),
    "funding_trend": dict(fn=s_funding_trend, family="資金費",
                          grid=dict(fund_thr=[0.0001, 0.0003], ema_len=[50, 100],
                                    atr_mult=[2.0, 3.0], rr=[1.5, 2.0]),
                          hypothesis="費率極端加上價格已在均線的反向側,代表擁擠部位正被趨勢反噬,順勢加入去槓桿方向;同樣依賴加密永續的投機性資金費機制,TradFi 永續不成立。",
                          expected_regime="加密市場趨勢中的去槓桿段(費率極端而價格已反向)。",
                          failure_regime="費率與價格同向(擁擠但趨勢仍延續、費率長期單邊);TradFi 永續一律不適用。",
                          asset_classes=["crypto"]),
}
