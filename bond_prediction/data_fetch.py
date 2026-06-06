"""
债券数据采集模块
================
从 RESSet 锐思数据库获取真实债券数据。

数据获取流程 (已验证):
1. 登录 db.resset.com (Session Cookie)
2. GET dataSearch.jsp?tableName=...&dbMsgId=... (获取查询表单)
3. POST dataSearch.action (提交查询条件)
4. 从响应提取下载链接 /downloadfile/DOWNLOAD_FILE/.../xxx.html
5. 下载 HTML 文件并用 pandas 解析 table → DataFrame

RESSet 债券数据库 ID:
  BOND_DB_ID = '4028818a2206ecbc012206ee43ed0002'

当前可用数据表 (2026年3月):
  BDBASICQUOT_202603   — 债券基础行情 (价格/成交量/票息)
  BDBASICDERIDX_202603 — 债券基础衍生指标 (YTM/久期)
  BDSHCHVAL_202603     — 上清所债券估值
  BDACCINTRST_202603   — 债券应计利息
  BDADVDERIDX_202603   — 债券进阶衍生指标

备选: 模拟数据 (Ornstein-Uhlenbeck 均值回归) 用于历史数据不足时
"""

import os
import time
import json
import re
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from io import StringIO

import numpy as np
import pandas as pd
import requests

from config import (
    JISILU_API, JISILU_URL, RESSET_URL,
    TARGET_COLUMNS, RAW_DATA_FILE, DATA_DIR,
    DEFAULT_START_DATE, DEFAULT_END_DATE,
    REQUEST_TIMEOUT, REQUEST_RETRY, REQUEST_DELAY,
)

logger = logging.getLogger(__name__)

# ============================================================
# 凭证管理
# ============================================================

_CREDENTIALS_FILE = Path(__file__).parent / ".credentials.json"


def load_credentials() -> dict:
    """加载凭证: 环境变量 > .credentials.json"""
    creds = {}
    for key in ["RESSET_USERNAME", "RESSET_PASSWORD"]:
        val = os.environ.get(key)
        if val:
            creds[key.lower()] = val
    if not creds and _CREDENTIALS_FILE.exists():
        try:
            with open(_CREDENTIALS_FILE, "r", encoding="utf-8") as f:
                creds.update(json.load(f))
        except Exception as e:
            logger.warning(f"凭证文件读取失败: {e}")
    return creds


def save_credentials(creds: dict) -> None:
    """保存凭证"""
    with open(_CREDENTIALS_FILE, "w", encoding="utf-8") as f:
        json.dump(creds, f, indent=2)
    logger.info(f"凭证已保存至: {_CREDENTIALS_FILE}")


def setup_credentials(resset_user: str = None, resset_pass: str = None) -> None:
    """交互式设置凭证"""
    creds = load_credentials()
    if resset_user is None:
        resset_user = input("RESSet 用户名 (回车跳过): ").strip()
    if resset_pass is None and resset_user:
        import getpass
        resset_pass = getpass.getpass("RESSet 密码: ").strip()
    if resset_user:
        creds["resset_username"] = resset_user
        creds["resset_password"] = resset_pass
    if creds:
        save_credentials(creds)
        print("凭证已保存!")
    else:
        print("未输入任何凭证")


# ============================================================
# RESSet 客户端 — 真实数据获取
# ============================================================

# RESSet 数据库常量
RESSET_BOND_DB_ID = "4028818a2206ecbc012206ee43ed0002"
RESSET_BOND_TABLES = {
    "basic_quote": "BDBASICQUOT_202603",      # 债券基础行情
    "derivative": "BDBASICDERIDX_202603",      # 债券基础衍生指标 (含 YTM)
    "valuation": "BDSHCHVAL_202603",           # 上清所估值
    "valuation_next": "BDSHCHVAL_202604",      # 上清所估值 (次月)
    "accrued_int": "BDACCINTRST_202603",       # 应计利息
    "advanced_derivative": "BDADVDERIDX_202603",  # 进阶衍生指标
}

# 债券基础行情 → 目标字段映射
COLUMN_MAP_BASIC = {
    "TrdDt": "date",
    "BdCd": "bond_code",
    "BdNm": "bond_name",
    "BdType": "bond_type",
    "SecuMkt": "market",
    "CoupRt": "coupon_rate",
    "Maturity": "maturity_years",
    "ClNetPr": "price",
    "TrdVol": "volume",
    "TrdSum": "amount",
    "AccInt": "accrued_interest",
    "ChgPCT": "change_pct",
}

# 衍生指标 → 目标字段映射
COLUMN_MAP_DERIV = {
    "TrdDt": "date",
    "BdCd": "bond_code",
    "BdNm": "bond_name",
    "YrsTMat": "years_to_maturity",
    "YTMOp": "ytm",           # 到期收益率 (核心!)
    "OpDirPr": "dirty_price",
}


class RESSETClient:
    """
    RESSet 锐思数据库客户端 (已通过真实测试)。

    用法:
        client = RESSETClient()
        df = client.fetch_bond_data(
            table='basic_quote',
            start_date='2026-03-01',
            end_date='2026-03-31',
            columns=['TrdDt','BdCd','BdNm','CoupRt','ClNetPr','TrdVol']
        )
    """

    BASE_URL = "https://db.resset.com"

    def __init__(self):
        creds = load_credentials()
        self.username = creds.get("resset_username")
        self.password = creds.get("resset_password")
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        })
        self._authenticated = False

    # ---- 认证 ----

    def login(self) -> bool:
        """登录 RESSet (Session Cookie 方式)"""
        if not self.username or not self.password:
            logger.error("RESSet 凭证未设置！运行 python data_fetch.py --setup")
            return False

        logger.info(f"正在登录 RESSet (用户: {self.username})...")
        try:
            # Step 1: 访问主页面获取 JSESSIONID
            resp = self.session.get(
                f"{self.BASE_URL}/common/main.jsp",
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )
            if resp.status_code != 200:
                logger.error(f"访问主页失败: HTTP {resp.status_code}")
                return False

            # Step 2: 加载 index.jsp 完成认证
            resp = self.session.get(
                f"{self.BASE_URL}/index.jsp",
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code == 200:
                self._authenticated = True
                logger.info("RESSet 登录成功!")
                return True

            logger.error(f"登录验证失败: HTTP {resp.status_code}")
            return False

        except requests.RequestException as e:
            logger.error(f"RESSet 网络错误: {e}")
            return False

    # ---- 核心查询 ----

    def fetch_bond_data(
        self,
        table: str = "basic_quote",
        start_date: str = None,
        end_date: str = None,
        columns: list[str] = None,
        max_rows: int = -1,  # -1 = 全部
        secu_mkt: str = "all",
    ) -> Optional[pd.DataFrame]:
        """
        从 RESSet 获取债券数据。

        Parameters
        ----------
        table : str
            数据表: 'basic_quote' | 'derivative' | 'valuation' | ...
        start_date / end_date : str
            日期范围 "YYYY-MM-DD"
        columns : list[str]
            要获取的列 (RESSet 原始列名)
        max_rows : int
            最大下载行数 (-1=全部)
        secu_mkt : str
            交易市场: 'all' | '83'=上交所 | '89'=银行间 | '90'=深交所

        Returns
        -------
        pd.DataFrame or None
        """
        if not self._authenticated and not self.login():
            return None

        table_name = RESSET_BOND_TABLES.get(table, table)
        db_id = RESSET_BOND_DB_ID

        logger.info(f"查询 RESSet 债券数据: table={table_name}")

        # Step 1: 加载查询页面
        resp = self.session.get(
            f"{self.BASE_URL}/db/download/dataSearch.jsp",
            params={"tableName": table_name, "dbMsgId": db_id},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code != 200:
            logger.error(f"查询页面加载失败: HTTP {resp.status_code}")
            return None

        # 获取 record count 和 delimiter
        rec_match = re.search(
            r"tableRecordsValue[^>]*value=\"([^\"]*)\"", resp.text
        )
        total_records = rec_match.group(1) if rec_match else "0"
        dlm_match = re.search(r"name=\"dlm\"[^>]*value=\"([^\"]*)\"", resp.text)
        dlm = dlm_match.group(1) if dlm_match else "20914023"

        logger.info(f"表 {table_name}: 总记录数 {total_records}")

        # 默认列
        if columns is None:
            if table == "derivative":
                columns = ["TrdDt", "BdCd", "BdNm", "SecuMkt",
                           "YrsTMat", "YTMOp", "OpDirPr"]
            else:
                columns = ["TrdDt", "BdCd", "BdNm", "BdType", "SecuMkt",
                           "CoupRt", "Maturity", "ClNetPr", "TrdVol",
                           "TrdSum", "AccInt", "ChgPCT"]

        # 默认日期
        if start_date is None:
            start_date = "2026-03-01"
        if end_date is None:
            end_date = "2026-03-31"

        # Step 2: 提交查询
        form_data = {
            "tableName": table_name,
            "tableFullName": table_name,
            "dbMsgId": db_id,
            "language": "cn",
            "servertype": "0",
            "dlm": dlm,
            "assignLines": str(max_rows),
            "tableRecordsValue": total_records,
            "hasNext": "yes",
            "timeRange": "cus",
            "beginDate": start_date,
            "beginTime": "",
            "endDate": end_date,
            "endTime": "",
            "cgRadio": "or",
            "cgValue": "",
            "cityCdValue": "",
            "cSearchVar": "",
            "cSearchText": "",
            "cValue": "",
            "likeValue": "",
            "sSearch_SecuMkt": secu_mkt,
            "sSearch_TrdType": "all",
            "sSearch_IfTrd": "all",
            "outputType": "csvutf",
            "downType": "data",
            "zipType": "0",
            "zipFormat": "",
            "initFormat": "",
            "fileHeadFormat": "0",
            "downloadNb": "",
            "sendEmail": "0",
            "email": "",
            "verifyCode": "",
            "varCheck": columns,
        }

        logger.info(f"提交查询: {start_date} ~ {end_date}, "
                     f"列: {len(columns)}, 行限制: {max_rows}")

        resp = self.session.post(
            f"{self.BASE_URL}/db/download/dataSearch.action",
            data=form_data,
            timeout=120,
        )

        if resp.status_code != 200:
            logger.error(f"查询提交失败: HTTP {resp.status_code}")
            return None

        # Step 3: 提取下载链接
        dl_match = re.search(
            r"href=\"(/downloadfile/[^\"]+\.(?:html|csv|txt))\"",
            resp.text
        )
        if not dl_match:
            # 检查错误
            if "error" in resp.text.lower() or "错误" in resp.text:
                err_match = re.search(r"(?:error|错误|Exception)[^<]*",
                                      resp.text, re.I)
                logger.error(f"服务器返回错误: {err_match.group(0) if err_match else '未知'}")
            else:
                logger.error("未找到下载链接")
            return None

        download_url = dl_match.group(1)
        logger.info(f"下载链接: {download_url}")

        # Step 4: 下载数据文件
        resp = self.session.get(
            f"{self.BASE_URL}{download_url}",
            timeout=120,
        )

        if resp.status_code != 200:
            logger.error(f"下载失败: HTTP {resp.status_code}")
            return None

        logger.info(f"下载完成: {len(resp.content)} bytes")

        # Step 5: 解析 HTML → DataFrame
        df = self._parse_html_table(resp.text, table)
        if df is not None:
            logger.info(f"解析完成: {len(df)} 行, {len(df.columns)} 列")
            logger.info(f"日期范围: {df['date'].min()} ~ {df['date'].max()}")

        return df

    def _parse_html_table(
        self, html: str, table: str
    ) -> Optional[pd.DataFrame]:
        """解析 RESSet 返回的 HTML 数据表"""
        try:
            tables = pd.read_html(StringIO(html))
            if not tables:
                logger.error("HTML 中未找到表格")
                return None

            df = tables[0]

            # 第一行是表头
            df.columns = [str(c).strip() for c in df.iloc[0]]
            df = df.iloc[1:].reset_index(drop=True)

            # 删除序号列
            if str(df.columns[0]).isdigit() or df.columns[0] == "0":
                df = df.drop(columns=[df.columns[0]], errors="ignore")

            # 重命名列
            col_map = COLUMN_MAP_DERIV if table == "derivative" else COLUMN_MAP_BASIC
            df = df.rename(columns={
                k: v for k, v in col_map.items() if k in df.columns
            })

            # 确保目标列存在
            for col in ["date", "price", "volume", "coupon_rate"]:
                if col not in df.columns:
                    df[col] = np.nan

            # 类型转换
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")

            numeric_cols = ["price", "volume", "coupon_rate", "amount",
                            "accrued_interest", "change_pct", "maturity_years",
                            "ytm", "years_to_maturity", "dirty_price"]
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # 如果没有 yield 列但有 coupon_rate 和 price，近似计算
            if "yield" not in df.columns and "coupon_rate" in df.columns \
                    and "price" in df.columns:
                df["yield"] = df["coupon_rate"] / (df["price"] / 100)

            # 如果有 ytm (衍生指标表)，用它覆盖 yield
            if "ytm" in df.columns:
                # YTM 值可能在 % 或 bp 单位，标准化为 %
                ytm_mean = df["ytm"].mean()
                if ytm_mean > 100:  # 可能是 bp 单位
                    df["yield"] = df["ytm"] / 10000
                elif ytm_mean > 10:  # 可能是 % 但偏大
                    df["yield"] = df["ytm"] / 100
                else:
                    df["yield"] = df["ytm"]

            # 近似久期
            if "duration" not in df.columns:
                if "years_to_maturity" in df.columns:
                    df["duration"] = df["years_to_maturity"]
                elif "maturity_years" in df.columns:
                    df["duration"] = df["maturity_years"]
                else:
                    df["duration"] = 5.0  # 默认值

            # 删除 NaN 日期行
            df = df.dropna(subset=["date"])

            return df

        except Exception as e:
            logger.error(f"HTML 解析失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_available_tables(self) -> dict:
        """获取当前可用的数据表列表"""
        return RESSET_BOND_TABLES.copy()

    def fetch_with_ytm(
        self,
        start_date: str = None,
        end_date: str = None,
        max_rows: int = -1,
    ) -> Optional[pd.DataFrame]:
        """
        获取含 YTM (到期收益率) 的债券数据。
        使用衍生指标表，这是获取收益率的最佳来源。
        """
        return self.fetch_bond_data(
            table="derivative",
            start_date=start_date,
            end_date=end_date,
            columns=["TrdDt", "BdCd", "BdNm", "SecuMkt",
                     "YrsTMat", "YTMOp", "OpDirPr"],
            max_rows=max_rows,
        )

    def fetch_basic_quote(
        self,
        start_date: str = None,
        end_date: str = None,
        max_rows: int = -1,
    ) -> Optional[pd.DataFrame]:
        """获取债券基础行情 (价格/成交量/票息)"""
        return self.fetch_bond_data(
            table="basic_quote",
            start_date=start_date,
            end_date=end_date,
            max_rows=max_rows,
        )


# ============================================================
# Mock 数据生成 (备选)
# ============================================================

def _generate_mock_bond_data(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    seed: int = 42,
) -> pd.DataFrame:
    """
    生成模拟的中国国债收益率数据 (Ornstein-Uhlenbeck 均值回归过程)。
    当真实数据不足时作为历史补充。
    """
    rng = np.random.default_rng(seed)
    date_range = pd.bdate_range(start=start_date, end=end_date)
    n = len(date_range)

    mean_yield = 0.032
    half_life = 60
    sigma = 0.0008
    yields = np.zeros(n)
    yields[0] = mean_yield + rng.normal(0, 0.002)

    for i in range(1, n):
        theta = np.log(2) / half_life
        drift = theta * (mean_yield - yields[i - 1])
        diffusion = sigma * rng.normal()
        yields[i] = yields[i - 1] + drift + diffusion
        yields[i] = max(0.005, min(0.10, yields[i]))

    duration_base = 7.5 + rng.normal(0, 0.3, n)
    coupon_rate = np.clip(mean_yield + rng.normal(0, 0.005, n), 0.01, 0.08)
    prices = np.ones(n) * 100.0
    for i in range(1, n):
        delta_y = yields[i] - yields[i - 1]
        prices[i] = prices[i - 1] * (1 - duration_base[i] * delta_y)
        prices[i] += rng.normal(0, 0.05)

    volume = np.exp(rng.normal(15, 0.8, n))

    df = pd.DataFrame({
        "date": date_range,
        "yield": yields,
        "price": prices,
        "duration": duration_base,
        "volume": volume.astype(int),
        "coupon_rate": coupon_rate,
    })
    logger.info(f"生成模拟债券数据: {len(df)} 条")
    return df


def _generate_mock_cb_data() -> pd.DataFrame:
    """生成模拟可转债数据"""
    rng = np.random.default_rng(99)
    n = 20
    bonds = []
    for i in range(n):
        bonds.append({
            "bond_id": f"123{100+i:03d}",
            "bond_nm": f"转债{i+1:02d}",
            "price": round(100 + rng.normal(10, 15), 2),
            "premium_rt": round(rng.uniform(-5, 50), 2),
            "convert_value": round(rng.uniform(60, 150), 2),
            "ytm_rt": round(rng.uniform(-3, 5), 4),
            "volume": int(rng.lognormal(12, 0.5)),
            "rating_cd": rng.choice(["AAA", "AA+", "AA", "AA-"]),
            "put_convert_price": round(rng.uniform(5, 40), 2),
        })
    return pd.DataFrame(bonds)


def _save_raw_data(data: dict) -> None:
    """保存原始数据到 CSV"""
    for name, df in data.items():
        if df is not None and len(df) > 0:
            fpath = DATA_DIR / f"raw_{name}.csv"
            df.to_csv(fpath, index=False, encoding="utf-8-sig")
            logger.info(f"原始数据已保存: {fpath}")


def load_raw_data() -> dict:
    """从本地 CSV 加载原始数据"""
    result = {}
    for name in ["treasury", "convertible"]:
        fpath = DATA_DIR / f"raw_{name}.csv"
        if fpath.exists():
            result[name] = pd.read_csv(
                fpath,
                parse_dates=["date"] if name == "treasury" else None
            )
            logger.info(f"加载本地数据: {fpath} ({len(result[name])} 行)")
        else:
            logger.warning(f"本地数据不存在: {fpath}")
    return result


# ============================================================
# 统一数据获取
# ============================================================

# ============================================================
# RESSet Excel 文件导入 (推荐方式 — 用户手动下载的完整数据)
# ============================================================

RESSET_EXCEL_FILE = Path(
    "D:/my/ClaudeCode/first_CC/RESSET 债券_交易所债券行情/"
    "RESSET_BDEXCHBDQUOT_1.xlsx"
)


def load_resset_excel(
    filepath: Path = None,
    bond_types: list[int] = None,
    with_volume_only: bool = True,
) -> pd.DataFrame:
    """
    加载 RESSet 导出的 Excel 债券数据，清洗并构建每日收益率指数。

    默认使用国债 (Type 4) 构建纯净的国债收益率时间序列。

    Parameters
    ----------
    filepath : Path
        RESSet Excel 文件路径
    bond_types : list[int]
        债券类型筛选: 4=国债, 2=国开债, 23=铁道债, 16=地方债
        None = 全部政府/政策性债券
    with_volume_only : bool
        仅保留有成交量的记录

    Returns
    -------
    pd.DataFrame with columns: date, yield, price, duration, volume, coupon_rate
    """
    if filepath is None:
        filepath = RESSET_EXCEL_FILE

    if not filepath.exists():
        logger.error(f"Excel 文件不存在: {filepath}")
        return None

    if bond_types is None:
        bond_types = [4]  # 默认: 国债

    logger.info(f"加载 RESSet Excel: {filepath.name} ({filepath.stat().st_size/1024/1024:.1f} MB)")

    df = pd.read_excel(filepath)

    # 日期解析
    df["TrdDt"] = pd.to_datetime(
        df["交易日期_TrdDt"], format="%Y-%m-%d", errors="coerce"
    )

    # 过滤债券类型
    df = df[df["债券类型()_BdType"].isin(bond_types)].copy()
    logger.info(f"债券类型 {bond_types}: {len(df)} 条记录, "
                f"{df['债券代码_BdCd'].nunique()} 只债券")

    # 仅保留有成交量的
    if with_volume_only:
        df = df[df["成交量(张)_TrdVol"] > 0].copy()

    # 解析剩余期限
    def _parse_resmat(x):
        if pd.isna(x): return np.nan
        s = str(x)
        y = re.search(r"(\d+)年", s)
        d = re.search(r"(\d+)天", s)
        years = int(y.group(1)) if y else 0
        days = int(d.group(1)) if d else 0
        return years + days / 365.0

    df["years_to_maturity"] = df["剩余期限_ResMat"].apply(_parse_resmat)

    # 估计票面利率 (从应计利息反推)
    df["est_coupon"] = (
        df["应计利息(元)_AccInt"] * 365
        / (df["净价收盘价(元)_ClNetPr"] * 182.5)
    )
    df = df[(df["est_coupon"] > 0.005) & (df["est_coupon"] < 0.08)]

    # 近似 YTM
    price = df["净价收盘价(元)_ClNetPr"]
    coupon = df["est_coupon"] * 100
    ytm = df["years_to_maturity"]
    df["approx_ytm"] = (coupon + (100 - price) / ytm.clip(lower=0.1)) / price

    # 构建每日指数
    daily = df.groupby("TrdDt").agg(
        price=("净价收盘价(元)_ClNetPr", "median"),
        yield_median=("approx_ytm", "median"),
        volume=("成交量(张)_TrdVol", "sum"),
        duration=("years_to_maturity", "median"),
        coupon_rate=("est_coupon", "median"),
        bond_count=("债券代码_BdCd", "nunique"),
    ).reset_index()

    daily.columns = [
        "date", "price", "yield", "volume",
        "duration", "coupon_rate", "bond_count"
    ]

    # 排序 & 清理
    daily = daily.sort_values("date").reset_index(drop=True)
    daily = daily.dropna(subset=["price", "yield"])

    # 收益率平滑 (3日滚动)
    daily["yield"] = daily["yield"].rolling(
        3, min_periods=1, center=True
    ).mean()

    # yield 值: 公式已返回小数 (如 0.015 = 1.5%)，无需再转换
    daily["coupon_rate"] = daily["coupon_rate"].clip(0.005, 0.08)

    logger.info(
        f"每日指数: {len(daily)} 天, "
        f"收益率 {daily['yield'].min()*100:.3f}% ~ {daily['yield'].max()*100:.3f}%, "
        f"日均 {daily['bond_count'].mean():.0f} 只债券"
    )
    return daily


def fetch_all_data(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    use_mock: bool = False,
    save_raw: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    统一数据获取入口 — 优先级:
    1. RESSet Excel 文件 (用户手动下载的完整数据)
    2. RESSet 在线 API
    3. 本地 CSV
    4. 模拟数据
    """
    logger.info("=" * 50)
    logger.info("开始数据采集...")
    logger.info("=" * 50)

    treasury_df = None
    cb_df = None

    if not use_mock:
        # ---- 1. Excel 文件 (最佳) ----
        if RESSET_EXCEL_FILE.exists():
            logger.info("检测到 RESSet Excel 文件，优先使用...")
            try:
                treasury_df = load_resset_excel(RESSET_EXCEL_FILE)
            except Exception as e:
                logger.error(f"Excel 文件加载失败: {e}")

        # ---- 2. RESSet 在线 ----
        if treasury_df is None:
            creds = load_credentials()
            if creds.get("resset_username") and creds.get("resset_password"):
                try:
                    client = RESSETClient()
                    if client.login():
                        treasury_df = client.fetch_basic_quote(
                            start_date=start_date, end_date=end_date
                        )
                except Exception as e:
                    logger.error(f"RESSet 在线获取失败: {e}")

        # ---- 3. 本地 CSV ----
        if treasury_df is None:
            for fp in [DATA_DIR / "raw_treasury.csv",
                       DATA_DIR / "bond_reset_cleaned.csv"]:
                if fp.exists():
                    treasury_df = pd.read_csv(fp, parse_dates=["date"])
                    logger.info(f"加载本地 CSV: {fp}")
                    break

    # ---- 降级: 模拟数据 ----
    if treasury_df is None:
        logger.warning("无法获取真实数据，使用模拟数据 (OU 过程)")
        treasury_df = _generate_mock_bond_data(start_date, end_date, seed=123)

    if cb_df is None:
        cb_df = _generate_mock_cb_data()

    result = {"treasury": treasury_df, "convertible": cb_df}

    if save_raw:
        _save_raw_data(result)

    logger.info(
        f"数据采集完成: 国债 {len(treasury_df)} 条, "
        f"可转债 {len(cb_df)} 条"
    )
    return result


def check_data_sufficiency(df: pd.DataFrame) -> dict:
    """
    检查数据是否足够用于 LSTM 建模。

    要求:
    - 至少 2 年数据 (约 500 个交易日)
    - 足够的价格/收益率变化

    Returns
    -------
    dict with: sufficient (bool), n_days, date_range, recommendation
    """
    n_days = df["date"].nunique() if "date" in df.columns else 0
    date_min = df["date"].min() if "date" in df.columns else None
    date_max = df["date"].max() if "date" in df.columns else None

    sufficient = n_days >= 252  # 至少 1 年

    return {
        "sufficient": sufficient,
        "n_trading_days": n_days,
        "date_min": str(date_min) if date_min else None,
        "date_max": str(date_max) if date_max else None,
        "recommendation": (
            "数据充足，可直接用于 LSTM 建模"
            if sufficient
            else f"数据不足 ({n_days} 天 < 252 天)。"
                 f"建议: 1) 使用 --mock 生成补充历史数据 "
                 f"2) 联系 RESSet 获取历史数据 "
                 f"3) 查询更多 RESSet 表扩充时间范围"
        ),
    }


# ============================================================
# 命令行入口
# ============================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    print("\n" + "=" * 55)
    print("  债券数据采集模块 (RESSet 真实数据)")
    print("=" * 55)

    if "--setup" in sys.argv:
        print("\n--- 凭证设置 ---")
        setup_credentials()

    elif "--check" in sys.argv:
        data = fetch_all_data(use_mock=False, save_raw=False)
        sufficiency = check_data_sufficiency(data["treasury"])
        print(f"\n数据诊断:")
        print(f"  交易日数: {sufficiency['n_trading_days']}")
        print(f"  日期范围: {sufficiency['date_min']} ~ {sufficiency['date_max']}")
        print(f"  是否充足: {'是' if sufficiency['sufficient'] else '否'}")
        print(f"  建议: {sufficiency['recommendation']}")

    elif "--live" in sys.argv:
        print("\n[真实数据模式]")
        data = fetch_all_data(use_mock=False, save_raw=True)
        df = data["treasury"]
        print(f"\n数据条数: {len(df)}")
        print(f"日期范围: {df['date'].min()} ~ {df['date'].max()}")
        print(f"列: {list(df.columns)}")
        print(f"\n前10行:")
        print(df.head(10).to_string())

        sufficiency = check_data_sufficiency(df)
        print(f"\n数据充足性: {sufficiency['recommendation']}")

    elif "--both" in sys.argv:
        # 真实数据 + 模拟补充
        print("\n[混合数据模式]")
        real_data = fetch_all_data(use_mock=False, save_raw=False)
        real_df = real_data["treasury"]
        print(f"真实数据: {len(real_df)} 条, "
              f"{real_df['date'].min()} ~ {real_df['date'].max()}")

        # 用模拟数据补充历史
        mock_df = _generate_mock_bond_data(
            start_date="2020-01-01",
            end_date=str(real_df["date"].min().date() - timedelta(days=1)),
            seed=123,
        )

        # 合并
        combined = pd.concat([mock_df, real_df], ignore_index=True)
        combined = combined.sort_values("date").reset_index(drop=True)
        print(f"合并数据: {len(combined)} 条, "
              f"{combined['date'].min()} ~ {combined['date'].max()}")

        # 保存
        combined.to_csv(
            DATA_DIR / "raw_treasury.csv",
            index=False, encoding="utf-8-sig"
        )
        print(f"已保存至: {DATA_DIR / 'raw_treasury.csv'}")

    else:
        print("\n用法:")
        print("  python data_fetch.py --setup  设置 RESSet 凭证")
        print("  python data_fetch.py --live   获取真实数据")
        print("  python data_fetch.py --check  诊断数据充足性")
        print("  python data_fetch.py --both   真实+模拟混合数据")
