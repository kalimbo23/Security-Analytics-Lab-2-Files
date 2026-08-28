"""
SAS821S Lab 2 - OFS Investigation - Full Reproducible Analysis
Omatako Financial Services: compromised-account / bulk KYC exfiltration incident

Run from the directory containing the supplied evidence CSVs and SHA256SUMS.txt.
Outputs are written to ./out (tables, model outputs) and ./figs (figures).
Requires: pandas, numpy, matplotlib, scikit-learn (see software_requirements.txt)
"""
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score)

Path("out").mkdir(exist_ok=True)
Path("figs").mkdir(exist_ok=True)

# =============================================================================
# SECTION 1 of 4: PRESERVE (Stage 1) and PREPARE (Stage 3)
# =============================================================================
DATA = Path(".")
FIGS = Path("figs")
OUT = Path("out")
pd.set_option("display.width", 140)

# ---------------------------------------------------------------------------
# STAGE 1: PRESERVE - verify SHA-256 hashes of all evidence files
# ---------------------------------------------------------------------------
def verify_hashes(sums_file="SHA256SUMS.txt"):
    ok = True
    with open(sums_file) as f:
        for line in f:
            digest, fname = line.strip().split(None, 1)
            fname = fname.strip()
            p = DATA / fname
            if not p.exists():
                print(f"MISSING: {fname}")
                ok = False
                continue
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            status = "OK" if h == digest else "MISMATCH"
            if status != "OK":
                ok = False
            print(f"{fname:45s} {status}")
    print("ALL HASHES VERIFIED" if ok else "HASH VERIFICATION FAILED")
    return ok

print("=" * 70)
print("STAGE 1: PRESERVE - evidence integrity")
print("=" * 70)
verify_hashes()

# ---------------------------------------------------------------------------
# STAGE 3: PREPARE - load, parse timestamps, quality checks
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STAGE 3: PREPARE - load and quality-check all evidence")
print("=" * 70)

employees = pd.read_csv(DATA / "ofs_employee_directory.csv")
assets = pd.read_csv(DATA / "ofs_asset_inventory.csv")
policy = pd.read_csv(DATA / "ofs_access_policy_matrix.csv")
email = pd.read_csv(DATA / "ofs_email_gateway_logs.csv", parse_dates=["timestamp"])
vpn = pd.read_csv(DATA / "ofs_vpn_authentication_logs.csv", parse_dates=["timestamp"],
                   keep_default_na=False, na_values=[""])
endpoint = pd.read_csv(DATA / "ofs_endpoint_process_logs.csv", parse_dates=["timestamp"])
files = pd.read_csv(DATA / "ofs_file_access_logs.csv", parse_dates=["timestamp"])
proxy = pd.read_csv(DATA / "ofs_proxy_dlp_logs.csv", parse_dates=["timestamp"])
intel = pd.read_csv(DATA / "ofs_threat_intelligence.csv", parse_dates=["first_seen", "last_updated"])
training = pd.read_csv(DATA / "ofs_access_session_training.csv", parse_dates=["session_start"],
                        keep_default_na=False, na_values=[""])
investigation = pd.read_csv(DATA / "ofs_access_session_investigation.csv", parse_dates=["session_start"],
                             keep_default_na=False, na_values=[""])

frames = {
    "employees": employees, "assets": assets, "policy": policy,
    "email": email, "vpn": vpn, "endpoint": endpoint, "files": files,
    "proxy": proxy, "intel": intel, "training": training, "investigation": investigation,
}

quality_rows = []
for name, df in frames.items():
    dup_col = "event_id" if "event_id" in df.columns else ("session_id" if "session_id" in df.columns else None)
    dups = df.duplicated(subset=[dup_col]).sum() if dup_col else df.duplicated().sum()
    quality_rows.append({
        "dataset": name,
        "rows": len(df),
        "cols": df.shape[1],
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_events": int(dups),
    })
quality = pd.DataFrame(quality_rows)
print(quality.to_string(index=False))
quality.to_csv(OUT / "b1_data_quality_summary.csv", index=False)

print("\nDtypes (files.csv example):")
print(files.dtypes)

# ---------------------------------------------------------------------------
# Derived fields
# ---------------------------------------------------------------------------
def add_time_fields(df, ts_col="timestamp"):
    df = df.copy()
    df["hour"] = df[ts_col].dt.hour
    df["weekday"] = df[ts_col].dt.dayofweek  # 0=Mon
    df["is_weekend"] = df["weekday"] >= 5
    return df

vpn = add_time_fields(vpn)
endpoint = add_time_fields(endpoint)
files = add_time_fields(files)
proxy = add_time_fields(proxy)
email = add_time_fields(email)

# off_hours vs each user's normal_start/normal_end from employee directory
emp_hours = employees.set_index("user_id")[["normal_start", "normal_end", "department",
                                              "role", "branch", "permitted_resource_groups",
                                              "risk_tier", "employment_status"]]

def to_minutes(t):
    h, m = map(int, t.split(":"))
    return h * 60 + m

emp_hours = emp_hours.copy()
emp_hours["start_min"] = emp_hours["normal_start"].apply(to_minutes)
emp_hours["end_min"] = emp_hours["normal_end"].apply(to_minutes)

def compute_off_hours(df):
    df = df.merge(emp_hours[["start_min", "end_min"]], left_on="user_id", right_index=True, how="left")
    minute_of_day = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df["off_hours"] = ~((minute_of_day >= df["start_min"]) & (minute_of_day <= df["end_min"])) | df["is_weekend"]
    return df.drop(columns=["start_min", "end_min"])

vpn = compute_off_hours(vpn)
files = compute_off_hours(files)

# download / upload MB
files["download_mb"] = np.where(files["action"].isin(["DOWNLOAD", "READ", "LIST"]),
                                 files["bytes_transferred"] / (1024 ** 2), 0.0)
proxy["upload_mb"] = proxy["bytes_out"] / (1024 ** 2)

# resource sensitivity flag + role/policy mismatch
sensitivity_rank = {"Internal": 1, "Confidential": 2, "Restricted": 3}
files["sensitivity_rank"] = files["resource_group"].map(
    policy.set_index("resource_group")["classification"].map(sensitivity_rank)
).fillna(files["sensitivity"].map(sensitivity_rank))

def permitted(row):
    perms = emp_hours.loc[row["user_id"], "permitted_resource_groups"] if row["user_id"] in emp_hours.index else ""
    perms = str(perms).split(";")
    return row["resource_group"] in perms

files["role_mismatch"] = ~files.apply(permitted, axis=1)

# new geography / new device per user (VPN)
vpn_sorted = vpn.sort_values(["user_id", "timestamp"])
seen_geo, seen_dev = {}, {}
new_geo_flags, new_dev_flags = [], []
for _, r in vpn_sorted.iterrows():
    u = r["user_id"]
    g = r["country"]
    d = r["device_id"]
    sg = seen_geo.setdefault(u, set())
    sd = seen_dev.setdefault(u, set())
    new_geo_flags.append(g not in sg)
    new_dev_flags.append(d not in sd)
    sg.add(g)
    sd.add(d)
vpn_sorted["new_geo"] = new_geo_flags
vpn_sorted["new_device"] = new_dev_flags
vpn = vpn_sorted

print("\nDerived fields added: hour, weekday, is_weekend, off_hours, download_mb,",
      "upload_mb, sensitivity_rank, role_mismatch (files), new_geo/new_device (vpn)")

print("\nSTAGE 3 complete.\n")

# save prepared frames for downstream use
files.to_pickle(OUT / "_files_prepared.pkl")
vpn.to_pickle(OUT / "_vpn_prepared.pkl")
proxy.to_pickle(OUT / "_proxy_prepared.pkl")
endpoint.to_pickle(OUT / "_endpoint_prepared.pkl")
email.to_pickle(OUT / "_email_prepared.pkl")
employees.to_pickle(OUT / "_employees_prepared.pkl")
assets.to_pickle(OUT / "_assets_prepared.pkl")
policy.to_pickle(OUT / "_policy_prepared.pkl")
intel.to_pickle(OUT / "_intel_prepared.pkl")

# =============================================================================
# SECTION 2 of 4: BASELINE (Stage 4) - B2 visualisations and B3 rule score
# =============================================================================

OUT = Path("out")
FIGS = Path("figs")

files = pd.read_pickle(OUT / "_files_prepared.pkl")
vpn = pd.read_pickle(OUT / "_vpn_prepared.pkl")
proxy = pd.read_pickle(OUT / "_proxy_prepared.pkl")
endpoint = pd.read_pickle(OUT / "_endpoint_prepared.pkl")
employees = pd.read_pickle(OUT / "_employees_prepared.pkl")

emp_dept = employees.set_index("user_id")["department"]
files["department"] = files["user_id"].map(emp_dept)
proxy["department"] = proxy["user_id"].map(emp_dept)
vpn["department"] = vpn["user_id"].map(emp_dept)

# ---------------------------------------------------------------------------
# B2 - VISUAL 1: sensitive-resource access by user, Customer Service dept
#     (individual baseline vs peer group of Customer Service officers)
# ---------------------------------------------------------------------------
cs_files = files[files["department"] == "Customer Service"]
sens_by_user = (cs_files[cs_files["sensitivity_rank"] >= 3]
                 .groupby("user_id").size().sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#c0392b" if u == "mhaingura" else "#2980b9" for u in sens_by_user.index]
ax.bar(sens_by_user.index, sens_by_user.values, color=colors)
ax.set_ylabel("Restricted/Confidential file events")
ax.set_title("Fig B2.1 - Sensitive resource access by Customer Service officer\n(peer-group baseline; mhaingura highlighted)")
ax.set_xlabel("user_id")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(FIGS / "b2_1_sensitive_access_by_user.png", dpi=140)
plt.close()

# ---------------------------------------------------------------------------
# B2 - VISUAL 2: off-hours external upload volume by user (all depts)
# ---------------------------------------------------------------------------
proxy["is_weekend_or_night"] = proxy["is_weekend"] | (proxy["hour"] < 6) | (proxy["hour"] >= 20)
upl = (proxy[proxy["is_weekend_or_night"]]
       .groupby("user_id")["upload_mb"].sum().sort_values(ascending=False).head(12))

fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#c0392b" if u == "mhaingura" else "#27ae60" for u in upl.index]
ax.bar(upl.index, upl.values, color=colors)
ax.set_ylabel("Off-hours external upload volume (MB)")
ax.set_title("Fig B2.2 - Off-hours/weekend external upload volume by user\n(top 12; mhaingura highlighted)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(FIGS / "b2_2_offhours_upload_by_user.png", dpi=140)
plt.close()

# ---------------------------------------------------------------------------
# B2 - VISUAL 3: VPN failed logins + new-geography events by user
# ---------------------------------------------------------------------------
vpn_fail = vpn[vpn["result"] == "FAILURE"].groupby("user_id").size()
vpn_geo = vpn[vpn["new_geo"]].groupby("user_id").size()
vpn_summary = pd.DataFrame({"failed_logins": vpn_fail, "new_geography_events": vpn_geo}).fillna(0)
vpn_summary = vpn_summary[(vpn_summary["failed_logins"] > 0) | (vpn_summary["new_geography_events"] > 1)]
vpn_summary = vpn_summary.sort_values("failed_logins", ascending=False).head(12)

fig, ax = plt.subplots(figsize=(7, 4))
idx = np.arange(len(vpn_summary))
ax.bar(idx - 0.2, vpn_summary["failed_logins"], width=0.4, label="Failed logins", color="#e67e22")
ax.bar(idx + 0.2, vpn_summary["new_geography_events"], width=0.4, label="New-geography events", color="#8e44ad")
ax.set_xticks(idx)
ax.set_xticklabels(vpn_summary.index, rotation=45, ha="right")
ax.set_title("Fig B2.3 - VPN failed logins and new-geography events by user")
ax.legend()
plt.tight_layout()
plt.savefig(FIGS / "b2_3_vpn_failures_geo.png", dpi=140)
plt.close()

# ---------------------------------------------------------------------------
# B2 - summary table: peer-group baseline stats for Customer Service dept
# ---------------------------------------------------------------------------
cs_users = employees[employees["department"] == "Customer Service"]["user_id"].tolist()
rows = []
for u in cs_users:
    uf = files[files["user_id"] == u]
    up = proxy[proxy["user_id"] == u]
    uv = vpn[vpn["user_id"] == u]
    rows.append({
        "user_id": u,
        "sensitive_file_events": int((uf["sensitivity_rank"] >= 3).sum()),
        "role_mismatch_events": int(uf["role_mismatch"].sum()),
        "total_download_mb": round(uf["download_mb"].sum(), 1),
        "total_upload_mb": round(up["upload_mb"].sum(), 1),
        "vpn_failed_logins": int((uv["result"] == "FAILURE").sum()),
        "new_geography_events": int(uv["new_geo"].sum()),
    })
peer_table = pd.DataFrame(rows).sort_values("sensitive_file_events", ascending=False)
peer_table.to_csv(OUT / "b2_customer_service_peer_baseline.csv", index=False)
print("B2 peer-group baseline table (Customer Service department):")
print(peer_table.to_string(index=False))

print("\nSaved figures: b2_1_sensitive_access_by_user.png, b2_2_offhours_upload_by_user.png,",
      "b2_3_vpn_failures_geo.png")

# ===========================================================================
# B3 - Transparent rule-based risk score
# ===========================================================================
print("\n" + "=" * 70)
print("B3: Transparent rule-based risk score")
print("=" * 70)

# Build a per-user-per-day risk score using >=4 indicators:
# 1. off-hours sensitive/export access (files)
# 2. role mismatch access (files)
# 3. VPN new-geography + failed logins (vpn)
# 4. large external upload volume (proxy)
# 5. high-risk endpoint process activity (endpoint)

files["date"] = files["timestamp"].dt.date
proxy["date"] = proxy["timestamp"].dt.date
vpn["date"] = vpn["timestamp"].dt.date
endpoint["date"] = endpoint["timestamp"].dt.date

f_agg = files.groupby(["user_id", "date"]).agg(
    off_hours_sensitive=("off_hours", lambda s: int(((s) & (files.loc[s.index, "sensitivity_rank"] >= 3)).sum())),
    role_mismatch_events=("role_mismatch", "sum"),
    bulk_export_events=("resource_group", lambda s: int((s == "CUSTOMER_EXPORT").sum())),
).reset_index()

p_agg = proxy.groupby(["user_id", "date"]).agg(
    upload_mb=("upload_mb", "sum"),
    blocked_dlp=("action", lambda s: int((s == "BLOCK").sum())),
).reset_index()

v_agg = vpn.groupby(["user_id", "date"]).agg(
    new_geo_events=("new_geo", "sum"),
    failed_logins=("result", lambda s: int((s == "FAILURE").sum())),
).reset_index()

e_agg = endpoint.groupby(["user_id", "date"]).agg(
    critical_process_events=("risk_level", lambda s: int((s == "Critical").sum())),
    unsigned_process_events=("signature_status", lambda s: int((s == "unsigned").sum())),
).reset_index()

risk = f_agg.merge(p_agg, on=["user_id", "date"], how="outer") \
             .merge(v_agg, on=["user_id", "date"], how="outer") \
             .merge(e_agg, on=["user_id", "date"], how="outer").fillna(0)

# indicator flags (transparent, each worth fixed points; threshold documented)
risk["ind_off_hours_sensitive"] = (risk["off_hours_sensitive"] >= 1).astype(int) * 15
risk["ind_role_mismatch"] = (risk["role_mismatch_events"] >= 1).astype(int) * 20
risk["ind_bulk_export"] = (risk["bulk_export_events"] >= 10).astype(int) * 25
risk["ind_large_upload"] = (risk["upload_mb"] >= 100).astype(int) * 20
risk["ind_blocked_dlp"] = (risk["blocked_dlp"] >= 1).astype(int) * 10
risk["ind_new_geo"] = (risk["new_geo_events"] >= 1).astype(int) * 15
risk["ind_failed_logins"] = (risk["failed_logins"] >= 2).astype(int) * 10
risk["ind_critical_process"] = (risk["critical_process_events"] >= 1).astype(int) * 20
risk["ind_unsigned_process"] = (risk["unsigned_process_events"] >= 1).astype(int) * 10

score_cols = [c for c in risk.columns if c.startswith("ind_")]
risk["risk_score"] = risk[score_cols].sum(axis=1)
risk["n_indicators_fired"] = (risk[score_cols] > 0).sum(axis=1)

ranked = risk.sort_values("risk_score", ascending=False)
top20 = ranked.head(20)[["user_id", "date", "risk_score", "n_indicators_fired",
                          "off_hours_sensitive", "role_mismatch_events", "bulk_export_events",
                          "upload_mb", "blocked_dlp", "new_geo_events", "failed_logins",
                          "critical_process_events", "unsigned_process_events"]]
top20.to_csv(OUT / "b3_ranked_user_day_risk_score.csv", index=False)
print(top20.to_string(index=False))

risk.to_pickle(OUT / "_risk_scored.pkl")
print("\nSaved: out/b3_ranked_user_day_risk_score.csv")

# =============================================================================
# SECTION 3 of 4: CORRELATE (Stage 6) - C1 cross-log timeline, D3 intel matches
# =============================================================================
OUT = Path("out")
files = pd.read_pickle(OUT / "_files_prepared.pkl")
vpn = pd.read_pickle(OUT / "_vpn_prepared.pkl")
proxy = pd.read_pickle(OUT / "_proxy_prepared.pkl")
endpoint = pd.read_pickle(OUT / "_endpoint_prepared.pkl")
email = pd.read_pickle(OUT / "_email_prepared.pkl")
intel = pd.read_pickle(OUT / "_intel_prepared.pkl")

START = pd.Timestamp("2026-09-11 16:00:00")
END = pd.Timestamp("2026-09-12 08:00:00")

rows = []

# Email
e = email[(email["recipient"] == "mhaingura") & email["timestamp"].between(START, END)]
for _, r in e.iterrows():
    interp = "Phishing email from newly-registered, unknown-reputation domain allowed to inbox (no block rule matched)" \
        if "unknown" in str(r["url_reputation"]) else "Routine email"
    rows.append((r["event_id"], r["timestamp"], "Email gateway", f"{r['verdict']} | {r['subject']} | sender={r['sender']} | url={r['url']}", interp))

# Endpoint - all mhaingura events in window, not just risky ones (to show ancestry)
p = endpoint[(endpoint["user_id"] == "mhaingura") & endpoint["timestamp"].between(START, END)]
for _, r in p.iterrows():
    interp_map = {
        "P00378": "User clicked the phishing link; Outlook spawned Chrome to the malicious URL",
        "P00379": "Chrome spawned mshta.exe to run a remote HTA payload - classic HTA-based dropper",
        "P00380": "mshta.exe spawned PowerShell with hidden window and Base64-encoded command - execution stage",
        "P00381": "PowerShell spawned rundll32.exe against a dropped file in a public/world-writable path - LOLBin defence evasion",
        "P00388": "PowerShell enumerated Domain Admins group - privilege/lateral-movement reconnaissance",
        "P00389": "PowerShell queried domain controller list (nltest) - further AD reconnaissance",
        "P00395": "7-Zip used to archive the entire KYC export folder into kyc_q3.zip - staging for exfiltration",
        "P00396": "rclone (unsigned) used to copy the archive to a remote cloud-sync target - exfiltration tooling",
    }
    interp = interp_map.get(r["event_id"], f"{r['parent_process']} -> {r['process_name']} (risk={r['risk_level']})")
    rows.append((r["event_id"], r["timestamp"], "Endpoint (EDR)", f"{r['parent_process']}->{r['process_name']} | {r['command_line'][:80]} | risk={r['risk_level']} | sig={r['signature_status']}", interp))

# VPN
v = vpn[(vpn["user_id"] == "mhaingura") & vpn["timestamp"].between(START, END)]
for _, r in v.iterrows():
    if r["country"] != "NA":
        interp = f"VPN attempt from {r['city']}, {r['country']} on unfamiliar device {r['device_id']} (client v{r['client_version']}, older/non-standard build) - result {r['result']}/{r['mfa_result']}"
    else:
        interp = f"Normal VPN session from Windhoek on corporate device - result {r['result']}/{r['mfa_result']}"
    rows.append((r["event_id"], r["timestamp"], "VPN/MFA", f"{r['result']} | mfa={r['mfa_result']} | {r['city']},{r['country']} | device={r['device_id']} | ip={r['source_ip']}", interp))

# Proxy / DLP
d = proxy[(proxy["user_id"] == "mhaingura") & proxy["timestamp"].between(START, END)]
for _, r in d.iterrows():
    if r["dlp_rule"] != "NONE":
        interp = f"DLP rule {r['dlp_rule']} matched bulk PII upload to {r['destination_domain']} - action {r['action']}"
    elif r["file_name"] == "update.hta":
        interp = "Endpoint fetched the second-stage HTA payload from the phishing domain"
    else:
        interp = "Background connection to attacker-controlled/uncategorised domain, consistent with C2 beaconing"
    rows.append((r["event_id"], r["timestamp"], "Proxy/DLP", f"{r['action']} | {r['destination_domain']} ({r['destination_ip']}) | {r['bytes_out']:,} bytes | file={r['file_name']}", interp))

# File access - only CUSTOMER_EXPORT / bulk or first+last of the mass-download runs (to keep timeline readable)
f_ = files[(files["user_id"] == "mhaingura") & files["timestamp"].between(START, END)]
f_export = f_[f_["resource_group"] == "CUSTOMER_EXPORT"].sort_values("timestamp").reset_index(drop=True)
# collapse consecutive DOWNLOAD bursts into summary rows, keep first/last event_id
def summarize_bursts(df):
    out = []
    df = df.reset_index(drop=True)
    i = 0
    while i < len(df):
        j = i
        while j + 1 < len(df) and (df.loc[j+1, "timestamp"] - df.loc[j, "timestamp"]).total_seconds() <= 90 \
              and df.loc[j+1, "action"] == df.loc[i, "action"]:
            j += 1
        out.append((i, j))
        i = j + 1
    return out

bursts = summarize_bursts(f_export)
for i, j in bursts:
    first, last = f_export.loc[i], f_export.loc[j]
    n = j - i + 1
    total_mb = f_export.loc[i:j, "bytes_transferred"].sum() / (1024**2)
    if n == 1:
        interp = f"{first['action']} of {first['resource_group']} resource despite role_mismatch (Customer Service Officer not permitted CUSTOMER_EXPORT)"
        rows.append((first["event_id"], first["timestamp"], "File access", f"{first['action']} {first['resource_path']} ({first['bytes_transferred']:,} bytes)", interp))
    else:
        interp = f"Burst of {n} consecutive CUSTOMER_EXPORT {first['action']} events ({total_mb:.1f} MB total) - bulk KYC export exceeding role authorisation"
        rows.append((f"{first['event_id']}..{last['event_id']}", first["timestamp"], "File access",
                     f"{n}x {first['action']} {first['resource_path'].rsplit('/',1)[0]}/* ({total_mb:.1f} MB, ends {last['timestamp']})", interp))

timeline = pd.DataFrame(rows, columns=["event_id", "timestamp", "source", "observed_action", "analytical_interpretation"])
timeline = timeline.sort_values("timestamp").reset_index(drop=True)
timeline.insert(0, "seq", range(1, len(timeline) + 1))
timeline.to_csv(OUT / "c1_correlated_timeline.csv", index=False)

print(timeline.to_string(index=False))
print(f"\n{len(timeline)} timeline rows across {timeline['source'].nunique()} sources.")
print("Sources:", timeline["source"].unique())

# Threat intel matches summary
print("\n--- Threat intelligence matches (D3) ---")
matches = intel[intel["indicator"].isin([
    "ofservices-portal.com", "196.250.34.77", "cdn-storage-sync.net", "45.83.64.12",
    "37ed5aea92bb7c32618ef6810a3967d36006f6ef420621cea199c2edd479edda"
])]
print(matches.to_string(index=False))
matches.to_csv(OUT / "d3_threat_intel_matches.csv", index=False)

# =============================================================================
# SECTION 4 of 4: DETECT (Stage 5) - D1/D2 supervised ML model
# =============================================================================
FIGS = Path("figs")
RANDOM_SEED = 42

training = pd.read_csv("ofs_access_session_training.csv", parse_dates=["session_start"],
                        keep_default_na=False, na_values=[""])
investigation = pd.read_csv("ofs_access_session_investigation.csv", parse_dates=["session_start"],
                             keep_default_na=False, na_values=[""])

FEATURES = [
    "new_device", "off_hours", "failed_logins_30m", "mfa_denials", "mfa_approvals",
    "unique_resources", "sensitive_resources", "denied_accesses", "files_read",
    "bytes_downloaded_mb", "data_upload_mb", "process_risk_score",
    "destination_risk_score", "peer_deviation_score", "impossible_travel",
    "privilege_mismatch",
]

X = training[FEATURES]
y = training["label"]

print("D1: Model design")
print(f"Training rows: {len(training)} | positive (suspicious) rate: {y.mean():.3f}")
print(f"Features used ({len(FEATURES)}): {FEATURES}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
)
print(f"Train: {len(X_train)} rows (pos rate {y_train.mean():.3f}) | "
      f"Test: {len(X_test)} rows (pos rate {y_test.mean():.3f})")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=3,
    class_weight="balanced", random_state=RANDOM_SEED
)
clf.fit(X_train, y_train)  # tree ensemble: raw features fine, no scaling needed

# Also fit logistic regression for comparison / interpretability
logit = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
logit.fit(X_train_s, y_train)

print("\n" + "=" * 70)
print("D2: Evaluation")
print("=" * 70)

def evaluate(model, X_te, y_te, name):
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    cm = confusion_matrix(y_te, pred)
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_te, pred)
    prec = precision_score(y_te, pred, zero_division=0)
    rec = recall_score(y_te, pred, zero_division=0)
    f1 = f1_score(y_te, pred, zero_division=0)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
    auc = roc_auc_score(y_te, proba)
    print(f"\n[{name}]")
    print(f"Confusion matrix (rows=actual, cols=predicted) [TN FP; FN TP]:\n{cm}")
    print(f"Accuracy={acc:.3f} Precision={prec:.3f} Recall={rec:.3f} "
          f"F1={f1:.3f} FNR={fnr:.3f} AUC={auc:.3f}")
    return dict(model=name, tn=tn, fp=fp, fn=fn, tp=tp, accuracy=acc,
                precision=prec, recall=rec, f1=f1, fnr=fnr, auc=auc)

results = []
results.append(evaluate(clf, X_test, y_test, "RandomForest"))
results.append(evaluate(logit, X_test_s, y_test, "LogisticRegression"))
pd.DataFrame(results).to_csv(OUT / "d2_model_evaluation.csv", index=False)

# Confusion matrix figure (Random Forest - primary model)
pred_rf = clf.predict(X_test)
cm = confusion_matrix(y_test, pred_rf)
fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Suspicious"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Suspicious"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Fig D2.1 - Random Forest confusion matrix (test set)")
plt.tight_layout()
plt.savefig(FIGS / "d2_1_confusion_matrix.png", dpi=140)
plt.close()

# Feature importance
importances = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 4.5))
importances.plot.barh(ax=ax, color="#2c3e50")
ax.invert_yaxis()
ax.set_title("Fig D1.1 - Random Forest feature importance")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(FIGS / "d1_1_feature_importance.png", dpi=140)
plt.close()
print("\nFeature importances:\n", importances)

# ---------------------------------------------------------------------------
# Score investigation set, export top 15
# ---------------------------------------------------------------------------
X_inv = investigation[FEATURES]
investigation["risk_probability"] = clf.predict_proba(X_inv)[:, 1]
investigation["predicted_label"] = clf.predict(X_inv)

def interpret(row):
    reasons = []
    if row["impossible_travel"] == 1:
        reasons.append("impossible travel")
    if row["privilege_mismatch"] == 1:
        reasons.append("privilege mismatch")
    if row["data_upload_mb"] > 50:
        reasons.append(f"large external upload ({row['data_upload_mb']:.0f} MB)")
    if row["destination_risk_score"] > 50:
        reasons.append("high-risk destination")
    if row["process_risk_score"] > 50:
        reasons.append("high-risk process behaviour")
    if row["new_device"] == 1:
        reasons.append("new device")
    if row["off_hours"] == 1:
        reasons.append("off-hours")
    if not reasons:
        reasons.append("elevated behavioural deviation from peer baseline")
    return "; ".join(reasons)

investigation["interpretation"] = investigation.apply(interpret, axis=1)

top15 = investigation.sort_values("risk_probability", ascending=False).head(15)[
    ["session_id", "session_start", "user_id", "risk_probability", "interpretation"]
].rename(columns={"risk_probability": "probability_score"})
top15.to_csv(OUT / "top_15_high_risk_sessions.csv", index=False)
print("\nD2: Top 15 highest-risk investigation sessions:")
print(top15.to_string(index=False))

investigation.to_pickle(OUT / "_investigation_scored.pkl")
print("\nSaved: out/top_15_high_risk_sessions.csv, out/d2_model_evaluation.csv,",
      "figs/d2_1_confusion_matrix.png, figs/d1_1_feature_importance.png")
