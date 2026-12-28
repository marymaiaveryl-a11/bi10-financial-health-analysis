"""Financial health of retail card customers (Business Intelligence Season 10, Round 1, Task 2).

Usage: python analysis.py path/to/consumer_financial_health_engagement_2025.csv
Prints every statistic, writes them to results.txt and saves charts to figures/.
"""
import os
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as st

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

HEALTH_STRESS, HEALTH_HEALTHY = 40, 80   # segment cutoffs given in the data
ENG_HIGH = 65                            # "highly engaged"
MIN_CUST = 30                            # smallest group compared in Q3

AGE_BINS = [0, 24, 34, 44, 54, 64, 120]
AGE_LABELS = ["<=24", "25-34", "35-44", "45-54", "55-64", "65+"]

RATIO_FEATURES = ["essential_spend_ratio", "online_spend_ratio", "spend_to_income_ratio",
                  "credit_utilization_ratio", "spending_volatility"]
BEHAVIOUR_FEATURES = ["transaction_count", "active_transaction_days", "category_diversity",
                      "transaction_recency_days", "engagement_score"]
COMPARE_FEATURES = RATIO_FEATURES + BEHAVIOUR_FEATURES

# Raw Vietnamese job titles -> broad groups (first match wins)
OCC_GROUPS = [
    ("Kỹ sư|Kiến trúc sư", "Engineering"),
    ("Lập trình viên|Kỹ thuật viên|Quản trị mạng|Quản trị viên", "IT & Technical"),
    ("Bác sĩ|Điều dưỡng|Y tá|[Dd]ược|Nha sĩ|Y sĩ", "Healthcare"),
    ("Kế toán|Kiểm toán|Kiểm soát viên|Tài chính", "Finance & Accounting"),
    ("Giáo viên|Giảng viên|Thủ thư|Đào tạo|[Gg]iáo sư", "Education"),
    ("Luật sư|Thẩm phán|Công chứng", "Legal"),
    ("[Gg]iám đốc|Quản lý|Trưởng|Chủ tịch", "Management"),
    ("Cán bộ|Thanh tra|Kiểm định|Công chức|Cảnh sát|Sĩ quan|Lính cứu hỏa|Kiểm lâm|Bộ đội|Quân đội",
     "Public Sector"),
    ("Chuyên viên|Nhà phân tích", "Specialist / Analyst"),
    ("Nhà |Nghiên cứu viên|Khoa học", "Professional / Science"),
    ("Nhân viên|Trợ lý|Thư ký|Điều phối", "Staff & Support"),
]
SEG_EN = {"Có dấu hiệu căng thẳng tài chính": "Stressed", "Cần theo dõi": "Watchlist",
          "Ổn định": "Stable", "Khỏe mạnh": "Healthy"}

REPORT = []


# ---------------------------------------------------------------- helpers
def log(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    REPORT.append(s)


def section(title):
    log("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=130, bbox_inches="tight")
    plt.close()


def label_bars(ax, bars, fmt="{:.1f}"):
    ymax = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + ymax * 0.01, fmt.format(h),
                ha="center", va="bottom", fontsize=9, fontweight="bold")


def auc_delta(pos, neg):
    """AUC (from the Mann-Whitney rank sum) and Cliff's delta = 2 * AUC - 1."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return np.nan, np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    auc = (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return auc, 2 * auc - 1


def group_occupation(name):
    for pat, lab in OCC_GROUPS:
        if re.search(pat, str(name)):
            return lab
    return "Unclassified"


def load(path):
    """Return the consumer-month table and a one-row-per-customer table."""
    dm = pd.read_csv(path)
    dm["month_num"] = pd.to_datetime(dm["analysis_month"]).dt.month
    dm["health_seg_en"] = dm["financial_health_segment"].map(SEG_EN).fillna(dm["financial_health_segment"])
    cust = dm.groupby("consumer_id").agg(
        health=("financial_health_score", "mean"),
        eng=("engagement_score", "mean"),
        n_stressed_months=("financial_health_score", lambda s: int((s < HEALTH_STRESS).sum())),
        age=("age", "first"), occupation=("occupation", "first"), province_city=("province_city", "first"),
    ).reset_index()
    cust["age_band"] = pd.cut(cust["age"], bins=AGE_BINS, labels=AGE_LABELS)
    cust["occupation_group"] = cust["occupation"].apply(group_occupation)
    cust["ever_stressed"] = cust["n_stressed_months"] > 0
    return dm, cust


# ---------------------------------------------------------------- Q1
def q1_distribution(dm, cust):
    section("Q1. Distribution of the financial health score, and seasonality")
    fh = dm["financial_health_score"]
    log(fh.describe().round(2).to_dict())
    log("Skew: {:.3f} | p05 {:.1f} | p25 {:.1f} | p50 {:.1f} | p75 {:.1f} | p90 {:.1f}".format(
        fh.skew(), *[fh.quantile(q) for q in (.05, .25, .50, .75, .90)]))
    seg = dm["health_seg_en"].value_counts()
    log("Share of consumer-months by health segment:")
    log(pd.DataFrame({"n": seg, "share_%": (seg / len(dm) * 100).round(2)}).to_string())
    mt = dm.groupby("month_num").agg(
        fh_mean=("financial_health_score", "mean"),
        stressed=("financial_health_score", lambda s: int((s < HEALTH_STRESS).sum())),
        credit_util=("credit_utilization_ratio", "mean"),
        spend_to_income=("spend_to_income_ratio", "mean")).round(3)
    log("By month:\n" + mt.to_string())
    n_s = int((fh < HEALTH_STRESS).sum())
    top2 = mt["stressed"].sort_values(ascending=False).head(2)
    log("Most stressed months: " + ", ".join(f"month {m} ({v})" for m, v in top2.items())
        + f" = {top2.sum() / n_s * 100:.0f}% of {n_s} stressed consumer-months")
    log(f"Customers ever stressed: {int(cust['ever_stressed'].sum())} | exactly 1 month: "
        f"{int((cust['n_stressed_months'] == 1).sum())} | 2+ months: {int((cust['n_stressed_months'] >= 2).sum())} | "
        f"yearly mean below {HEALTH_STRESS}: {int((cust['health'] < HEALTH_STRESS).sum())}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.histplot(fh, bins=40, kde=True, color="#1f77b4", edgecolor="black", alpha=0.6, ax=ax[0])
    ax[0].axvline(HEALTH_STRESS, color="red", ls="--", label=f"Stressed (<{HEALTH_STRESS})")
    ax[0].axvline(HEALTH_HEALTHY, color="green", ls="--", label=f"Healthy (>={HEALTH_HEALTHY})")
    ax[0].axvline(fh.median(), color="black", lw=1, label=f"Median ({fh.median():.1f})")
    ax[0].set(xlabel="Financial health score", ylabel="Consumer-months")
    ax[0].set_title("Distribution of financial health score", fontweight="bold")
    ax[0].legend()
    v = seg.reindex(["Stressed", "Watchlist", "Stable", "Healthy"]) / len(dm) * 100
    bars = ax[1].bar(v.index, v.values, color=["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"],
                     edgecolor="black", alpha=0.85)
    ax[1].set_ylim(0, v.max() * 1.15)
    label_bars(ax[1], bars, "{:.1f}%")
    ax[1].set_ylabel("%")
    ax[1].set_title("Share of consumer-months by health segment", fontweight="bold")
    save_fig("q1_health_distribution")


# ---------------------------------------------------------------- Q2
def partial_spearman(dm, x, y, ctrl):
    R = dm[[x, y] + ctrl].dropna().rank()
    A = np.column_stack([R[ctrl].values, np.ones(len(R))])
    rx = R[x] - A @ np.linalg.lstsq(A, R[x], rcond=None)[0]
    ry = R[y] - A @ np.linalg.lstsq(A, R[y], rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def q2_factors(dm):
    section("Q2. Factors associated with low financial health")
    fh = dm["financial_health_score"]
    sub = dm[RATIO_FEATURES + ["financial_health_score"]].dropna()
    X = np.column_stack([sub[RATIO_FEATURES].values, np.ones(len(sub))])
    y = sub["financial_health_score"].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    log(f"OLS health ~ {len(RATIO_FEATURES)} ratios: R2 = {r2:.3f} (high: the score is largely built from these ratios)")

    corr = (dm[COMPARE_FEATURES + ["financial_health_score"]].corr(method="spearman")["financial_health_score"]
            .drop("financial_health_score").sort_values())
    log("Spearman correlation with the health score:\n" + corr.round(3).to_string())

    p1 = partial_spearman(dm, "engagement_score", "financial_health_score", ["online_spend_ratio"])
    p2 = partial_spearman(dm, "engagement_score", "financial_health_score",
                          ["online_spend_ratio", "spend_to_income_ratio", "credit_utilization_ratio"])
    log(f"Engagement vs health: raw {corr['engagement_score']:+.3f} | controlling online spend {p1:+.3f} | "
        f"also spend-to-income and credit utilisation {p2:+.3f}")

    stressed, healthy = dm[fh < HEALTH_STRESS], dm[fh >= HEALTH_HEALTHY]
    cmp_ = pd.DataFrame({"stressed_med": stressed[COMPARE_FEATURES].median(),
                         "healthy_med": healthy[COMPARE_FEATURES].median()}).round(3)
    cmp_["cliffs_delta"] = [round(auc_delta(stressed[c], healthy[c])[1], 3) for c in COMPARE_FEATURES]
    log(f"Stressed ({len(stressed)}) vs Healthy ({len(healthy)}), Cliff's delta:\n"
        + cmp_.sort_values("cliffs_delta", key=abs, ascending=False).to_string())

    lab = dm[dm["next_month_low_health_flag"].notna()]
    pos = lab["next_month_low_health_flag"].astype(int) == 1
    log(f"Early warning for low health next month ({int(pos.sum())} positives / {len(lab)} rows), single-variable AUC:")
    for c in RATIO_FEATURES:
        log(f"  {c:26s} {auc_delta(lab.loc[pos, c], lab.loc[~pos, c])[0]:.3f}")
    h = -lab["financial_health_score"]
    log(f"  {'current health (reversed)':26s} {auc_delta(h[pos], h[~pos])[0]:.3f}")

    cols = ["financial_health_score"] + RATIO_FEATURES + ["category_diversity", "transaction_recency_days"]
    cm = dm[cols].corr(method="spearman")
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, mask=np.triu(np.ones_like(cm, dtype=bool)), annot=True, fmt=".2f", cmap="vlag",
                vmin=-1, vmax=1, linewidths=0.5, cbar_kws={"label": "Spearman rho"})
    plt.title("Health score and key ratios", fontweight="bold")
    save_fig("q2_correlation_heatmap")


# ---------------------------------------------------------------- Q3
def q3_groups(cust):
    section("Q3. Differences by age, occupation and province (customer level)")
    for dim, name, min_n in [("age_band", "Age band", 1), ("occupation_group", "Occupation group", MIN_CUST),
                             ("province_city", "Province / city", MIN_CUST)]:
        g = cust.groupby(dim, observed=True).agg(
            n_cust=("consumer_id", "nunique"), health=("health", "mean"), sd=("health", "std"),
            ever_stressed_pct=("ever_stressed", lambda s: s.mean() * 100))
        g = g[g["n_cust"] >= min_n].sort_values("health")
        g["ci95"] = st.t.ppf(0.975, g["n_cust"] - 1) * g["sd"] / np.sqrt(g["n_cust"])
        groups = [x["health"].values for _, x in cust.groupby(dim, observed=True) if len(x) >= min_n]
        H, p = st.kruskal(*groups)
        allv = np.concatenate(groups)
        eta = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in groups) / ((allv - allv.mean()) ** 2).sum()
        log(f"\n[{name}] Kruskal-Wallis H={H:.2f}, p={p:.4g} | eta^2={eta:.4f} ({len(g)} groups, min n={min_n})")
        log(g[["n_cust", "health", "ci95", "ever_stressed_pct"]].round(2).to_string())
        if dim == "occupation_group":
            fig, ax = plt.subplots(figsize=(8, 0.45 * len(g) + 1.5))
            ax.barh(g.index.astype(str), g["health"], xerr=g["ci95"], color="#2b5c8f", height=0.55, capsize=3)
            ax.set_xlim(0, 100)
            for i, (v, e) in enumerate(zip(g["health"], g["ci95"])):
                ax.text(v + e + 1, i, f"{v:.1f}", va="center", fontsize=9, fontweight="bold")
            ax.set_xlabel("Average financial health score (95% CI)")
            ax.set_title("Health score by occupation group", fontweight="bold")
            save_fig("q3_occupation")


# ---------------------------------------------------------------- Q4
def q4_crossover(dm, cust):
    section(f"Q4. Stressed but highly engaged (health < {HEALTH_STRESS} and engagement >= {ENG_HIGH})")
    fh, eng = dm["financial_health_score"], dm["engagement_score"]
    cross = (fh < HEALTH_STRESS) & (eng >= ENG_HIGH)
    n_cm = cross.groupby(dm["consumer_id"]).sum()
    log(f"Consumer-months: {int(cross.sum())}/{len(dm):,} ({cross.mean() * 100:.2f}%)")
    log(f"Customers with 1+ such month: {int((n_cm >= 1).sum())}/{len(cust)} ({(n_cm >= 1).mean() * 100:.2f}%) | "
        f"2+ months: {int((n_cm >= 2).sum())}")
    log(f"Same rule on yearly averages: {int(((cust['health'] < HEALTH_STRESS) & (cust['eng'] >= ENG_HIGH)).sum())} customers")
    sens = pd.DataFrame({c: {"month_rows": int(((fh < HEALTH_STRESS) & (eng >= c)).sum()),
                             "customers": int(dm[(fh < HEALTH_STRESS) & (eng >= c)]["consumer_id"].nunique())}
                         for c in (55, 60, ENG_HIGH, 70, 75)}).T
    sens.index.name = "engagement cutoff"
    log("Sensitivity to the engagement cutoff:\n" + sens.to_string())
    cols = ["financial_health_score", "engagement_score", "credit_utilization_ratio", "spend_to_income_ratio",
            "essential_spend_ratio", "online_spend_ratio", "category_diversity", "transaction_count"]
    log("Profile (mean, consumer-month):\n" + pd.DataFrame(
        {"crossover": dm.loc[cross, cols].mean(), "all_others": dm.loc[~cross, cols].mean()}).round(3).to_string())

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(fh[~cross], eng[~cross], s=12, alpha=0.25, color="#4c72b0", label="Other consumer-months")
    ax.scatter(fh[cross], eng[cross], s=18, alpha=0.7, color="#d95f02", label="Stressed and highly engaged")
    ax.axvline(HEALTH_STRESS, color="red", ls="--", label=f"Health cutoff = {HEALTH_STRESS}")
    ax.axhline(ENG_HIGH, color="blue", ls="--", label=f"Engagement cutoff = {ENG_HIGH}")
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Financial health score", ylabel="Engagement score")
    ax.set_title("Financial health vs engagement", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    save_fig("q4_crossover")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    dm, cust = load(sys.argv[1])
    section("DATA")
    log(f"{len(dm):,} consumer-months | {len(cust)} customers")
    q1_distribution(dm, cust)
    q2_factors(dm)
    q3_groups(cust)
    q4_crossover(dm, cust)
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT).strip() + "\n")


if __name__ == "__main__":
    main()
