import akshare as ak, pandas as pd, numpy as np
pd.set_option("display.width", 220)

p = pd.read_parquet("data/stock/pred_ens9.parquet")
p["date"] = pd.to_datetime(p["date"]); p["code"] = p["code"].astype(str).str.zfill(6)
last = p.groupby(p["date"].dt.to_period("M"))["date"].max().values
h = p[p["date"].isin(last)].copy().sort_values(["date","score"], ascending=[True,False])
top = h.groupby("date").head(10)
hold = {}
for d, g in top.groupby("date"):
    hold.setdefault(d.year + 1, []).extend(g["code"].tolist())

div = {}
for y in range(2019, 2026):
    df = ak.stock_fhps_em(date=f"{y}1231")
    cols = list(df.columns)
    dy_c = [c for c in cols if "股息率" in c]
    dy_c = dy_c[0] if dy_c else cols[6]
    d = df[[cols[0], dy_c]].copy()
    d.columns = ["code","dy"]
    d["code"] = d["code"].astype(str).str.zfill(6)
    d["dy"] = pd.to_numeric(d["dy"], errors="coerce")
    div[y+1] = d.dropna().groupby("code")["dy"].max()

rows=[]
for yr in sorted(set(hold) & set(div)):
    codes = pd.Index(hold[yr]).unique()
    d = div[yr]
    # NaN = non-payer = 0 yield.  denominator = ALL held codes present in that year's file
    present = codes.intersection(d.index.union(d.index))
    v = d.reindex(codes)
    have = v.notna()
    v_all = v.fillna(0.0)
    rows.append(dict(year=yr, n_hold=len(codes),
                     payer_rate=have.sum()/max(present.size,1),
                     yld_on_payers=v.mean(), yld_true=v_all.mean(),
                     mkt_med=d.median()))
t=pd.DataFrame(rows)
print(t.to_string(index=False, float_format=lambda x:"%.4f"%x))
w=(t["yld_true"]*t["n_hold"]).sum()/t["n_hold"].sum()
print("\nweighted TRUE dividend yield of ens9 top10: %.4f"%w)
for s in (1.0,0.8,0.6,0.4):
    print("  scale %.1f -> +%.2f pp/yr"%(s, w*100*s))
t.to_csv("data/stock/_r5l_div.csv", index=False, encoding="utf-8")
