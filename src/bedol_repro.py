"""Shared utilities for the public BEDOL reproducibility notebooks.

This module deliberately contains only the code required to rebuild the released
experiments from the public CSV files. It does not contain cached paper outputs.
"""

from pathlib import Path
from bedol_models import BEDOLFamily, cosine_tf
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score

LOOKBACK = 168
HORIZON = 24
TRAIN_STRIDE = 6
VAL_STRIDE = 12
TEST_STRIDE = 6
TARGET = "solar_power_filled"

WEATHER = [
    "temp_mean", "temp_min", "temp_max", "precip", "vapor_pressure",
    "dew_point", "sunshine_duration", "solar_radiation", "cloud_cover",
    "ground_temp", "air_temp", "wind_speed", "air_pressure",
    "relative_humidity",
]

HP = dict(
    hidden_dim=96,
    latent_dim=48,
    site_emb_dim=8,
    dropout=0.11731530334443374,
    lr=7.805065557387398e-4,
    weight_decay=3.585216816340529e-5,
    tf_start=0.670244553854209,
    tf_zero_fraction=0.5973738802854409,
    kl_weight=6.25644792681947e-5,
    prior_sigma=0.5,
)
LOSS_W = dict(huber=0.20, ramp=0.04, energy=0.015, nll=0.08)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_public_data(data_dir, manifest_path):
    manifest = pd.read_csv(manifest_path)
    if manifest.site_id.duplicated().any():
        raise ValueError("Duplicate site in the manifest")
    frames = {}
    for _, row in manifest.iterrows():
        path = Path(data_dir) / row["filename"]
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Rename the public CSV files exactly as listed "
                "in configs/site_manifest.csv and place them in data/."
            )
        df = pd.read_csv(path)
        df["ds"] = pd.to_datetime(df["interval_start_kst"])
        df = df.sort_values("ds").reset_index(drop=True)
        if len(df) != int(row["rows"]) or not df.site_id.eq(row["site_id"]).all():
            raise ValueError(f"Unexpected site or row count in {path.name}")
        if df.ds.isna().any() or not df.ds.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            raise ValueError(f"Duplicate or missing timestamp in {path.name}")
        if df[TARGET].isna().any():
            raise ValueError(f"{row['site_id']}: {TARGET} contains missing values.")
        frames[row["site_id"]] = df
    return manifest, frames


def audit_public_data(frames, manifest):
    rows = []
    for _, m in manifest.iterrows():
        df = frames[m["site_id"]]
        rows.append({
            "site_id": m["site_id"],
            "filename": m["filename"],
            "rows_loaded": len(df),
            "rows_manifest": int(m["rows"]),
            "start_loaded": str(df["ds"].min()),
            "end_loaded": str(df["ds"].max()),
            "target_missing": int(df[TARGET].isna().sum()),
            "target_imputed_rows": int(df["target_imputed"].sum()),
            "quality_flagged_rows": int((df["quality_flag"] != "ok").sum()),
            "recommended_eval_rows": int(df["recommended_for_evaluation"].sum()),
        })
    return pd.DataFrame(rows)


def prepare_frames(frames, splits):
    """Fit robust weather statistics and plant scales on the training periods alone."""
    if set(frames) != set(splits.site_id) or splits.site_id.duplicated().any():
        raise ValueError("Supply one split per source site")
    boundaries = splits.set_index("site_id")
    train = {}
    for site, df in frames.items():
        sp = boundaries.loc[site]
        i, j = int(sp.train_hours), int(sp.train_hours + sp.val_hours)
        expected = pd.to_datetime([sp.train_end, sp.val_start, sp.val_end, sp.test_start, sp.test_end], format="mixed")
        if len(df) != j + int(sp.test_hours) or not (df.ds.iloc[[i-1, i, j-1, j, -1]].values == expected.values).all():
            raise ValueError(f"Split boundaries disagree with the hourly data for {site}")
        train[site] = df.iloc[:i]

    w = np.concatenate([d[WEATHER].to_numpy(float) for d in train.values()])
    lo, median, hi = np.percentile(w, [10, 50, 90], axis=0)
    spread = np.where(hi-lo < 10*np.finfo(float).eps, 1, hi-lo)
    proc, meta = {}, {}
    future = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
    history = ["y_norm", *WEATHER, *future, "quality_ok"]
    for site, df in frames.items():
        # The column called capacity is a normalization scale, not rated capacity.
        scale = float(train[site][TARGET].quantile(.995))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid training scale for {site}")
        z = df.copy()
        z[WEATHER] = (z[WEATHER].to_numpy(float) - median) / spread
        z["y_norm"] = z[TARGET].to_numpy(np.float32) / scale
        z["quality_ok"] = z.quality_flag.eq("ok").astype(float)
        t = z.ds.dt
        for name, value, period in [("hour", t.hour, 24), ("dow", t.dayofweek, 7), ("doy", t.dayofyear, 365.25)]:
            z[name+"_sin"] = np.sin(2*np.pi*value/period)
            z[name+"_cos"] = np.cos(2*np.pi*value/period)
        if not np.isfinite(z[history].to_numpy(float)).all():
            raise ValueError(f"Nonfinite inputs for {site}")
        proc[site] = z
        meta[site] = {"capacity": scale}
    return proc, meta, {s: i for i, s in enumerate(frames)}, history, future


def build_origins(proc, splits, site, split_name, stride):
    """Return first-target indices. Apply the stride before masking a full path."""
    sp = splits.loc[splits.site_id.eq(site)].iloc[0]
    tr, val = int(sp.train_hours), int(sp.val_hours)
    start, stop = {"train": (LOOKBACK, tr), "val": (tr, tr+val),
                   "test": (tr+val, len(proc[site]))}[split_name]
    flag = "recommended_for_training_filled" if split_name == "train" else "recommended_for_evaluation"
    ids = np.arange(start, stop-HORIZON+1, stride)
    ok = proc[site][flag].eq(1).to_numpy()
    return ids[ok[ids[:, None] + np.arange(HORIZON)].all(axis=1)]


class SolarWindows(Dataset):
    def __init__(
        self, proc, splits, site_to_idx, hist_features, future_features, split_name, stride=None
    ):
        self.proc = proc
        self.site_to_idx = site_to_idx
        self.hist_features = hist_features
        self.future_features = future_features
        stride = stride or {
            "train": TRAIN_STRIDE,
            "val": VAL_STRIDE,
            "test": TEST_STRIDE,
        }[split_name]
        self.items = [
            (site, int(i)) for site in proc
            for i in build_origins(proc, splits, site, split_name, stride)
        ]
        self.data = {
            s: (torch.from_numpy(d[hist_features].to_numpy(np.float32)),
                torch.from_numpy(d[future_features].to_numpy(np.float32)), d.ds.astype(str).tolist())
            for s, d in proc.items()
        }

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        site, i = self.items[k]
        hist, fut, times = self.data[site]
        return (hist[i-LOOKBACK:i], fut[i:i+HORIZON], torch.tensor(self.site_to_idx[site]),
                hist[i:i+HORIZON, 0], site, times[i], times[i:i+HORIZON])


class BEDOL(BEDOLFamily):
    """Shared, input-only state transition and post-encoder site embedding."""
    def __init__(self, n_hist, n_fut, n_sites, variant="full"):
        if (n_hist, n_fut) != (22, 6):
            raise ValueError("Use the released history and calendar feature order.")
        if variant not in {"full", "no_bayesian_latent", "no_site_embedding",
                           "no_nlinear_anchor", "fixed_transition", "no_teacher_forcing"}:
            raise ValueError(variant)
        super().__init__(
            "SelectiveSSM", n_hist, n_sites, hidden_dim=HP["hidden_dim"],
            latent_dim=HP["latent_dim"], site_emb_dim=HP["site_emb_dim"],
            dropout=HP["dropout"], prior_sigma=HP["prior_sigma"],
            use_bayes=variant != "no_bayesian_latent", use_nlinear=variant != "no_nlinear_anchor",
            use_site_embedding=variant != "no_site_embedding",
            encoder_params={"fixed_transition": variant == "fixed_transition"},
        )
        self.variant = variant

    def forward(self, hist, fut, site, y_true=None, tf_ratio=0., sample=True):
        # BEDOLFamily consumes y[j] only after producing the prediction at j.
        tf_ratio = 0. if self.variant == "no_teacher_forcing" else tf_ratio
        return super().forward(hist, fut, site, y_true, tf_ratio, sample)


def bedol_loss(model, pred, logs, y, n_train):
    err = pred - y
    mse = err.square().mean()
    huber = nn.functional.huber_loss(pred, y, delta=.1)
    ramp = err.diff(dim=1).square().mean()
    energy = err.sum(1).square().mean() / HORIZON
    nll = (.5*torch.exp(-2*logs)*err.square() + logs).mean()
    return (mse + LOSS_W["huber"]*huber + LOSS_W["ramp"]*ramp +
            LOSS_W["energy"]*energy + LOSS_W["nll"]*nll +
            HP["kl_weight"]*model.kl()/n_train)


def make_loader(ds, batch_size=128, shuffle=False):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


@torch.no_grad()
def validation_mse(model, ds, device, batch_size=128):
    model.eval()
    vals = []
    for hist, fut, site, y, *_ in make_loader(ds, batch_size, False):
        hist, fut, site, y = (
            hist.to(device),
            fut.to(device),
            site.to(device),
            y.to(device),
        )
        pred, *_ = model(hist, fut, site, sample=False)
        vals.append(float(((pred - y) ** 2).sum().cpu()))
    return float(np.sum(vals) / (len(ds)*HORIZON))


def train_one(
    seed,
    variant,
    train_ds,
    val_ds,
    n_hist,
    n_fut,
    n_sites,
    device,
    max_epochs,
    patience,
    batch_size=128,
):
    seed_everything(seed)
    model = BEDOL(n_hist, n_fut, n_sites, variant).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"]
    )
    best = float("inf")
    best_state = None
    bad = 0

    for epoch in range(max_epochs):
        model.train()
        tf = cosine_tf(epoch, max_epochs, HP["tf_start"], HP["tf_zero_fraction"])
        for hist, fut, site, y, *_ in make_loader(train_ds, batch_size, True):
            hist, fut, site, y = (
                hist.to(device),
                fut.to(device),
                site.to(device),
                y.to(device),
            )
            opt.zero_grad(set_to_none=True)
            pred, logs, _ = model(
                hist, fut, site, y_true=y, tf_ratio=tf, sample=True
            )
            loss = bedol_loss(model, pred, logs, y, len(train_ds))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        score = validation_mse(model, val_ds, device, batch_size)
        print(
            f"seed={seed} variant={variant} epoch={epoch+1:03d} "
            f"val_mse={score:.6f}"
        )
        if score < best - 1e-6:
            best = score
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def predict_ensemble(
    models, ds, proc, meta, device, batch_size=128, mc_samples=0
):
    """Use posterior means for a fast check or average sampled weight draws."""
    rows = []
    for hist, fut, site, y, names, origins, _ in make_loader(ds, batch_size, False):
        x, f, sid = hist.to(device), fut.to(device), site.to(device)
        draws = [
            m.eval()(x, f, sid, sample=mc_samples > 0)[0]
            for m in models for _ in range(max(1, mc_samples))
        ]
        pred = torch.stack(draws).mean(0).cpu().numpy()
        cap = np.array([meta[s]["capacity"] for s in names])
        t = pd.to_datetime(list(origins)).repeat(HORIZON)
        h = np.tile(np.arange(1, HORIZON+1), len(origins))
        rows.append(pd.DataFrame(dict(site_id=np.repeat(names, HORIZON), origin=t, horizon=h,
            target_time=t+pd.to_timedelta(h-1, unit="h"), y_true=(y.numpy()*cap[:,None]).ravel(),
            pred=(pred*cap[:,None]).ravel(), capacity=np.repeat(cap, HORIZON))))
    result = pd.concat(rows, ignore_index=True)
    for site, g in result.groupby("site_id"):
        flags = proc[site].set_index("ds").loc[g.target_time, ["recommended_for_evaluation", "target_imputed"]]
        result.loc[g.index, ["eval_flag", "target_imputed"]] = flags.to_numpy()
    return result.astype({"eval_flag":int, "target_imputed":int})


def summarize_predictions(df, primary_only=True):
    x = (
        df[df.eval_flag.eq(1)].copy()
        if primary_only and "eval_flag" in df.columns
        else df.copy()
    )
    rows = []
    for site, g in x.groupby("site_id"):
        err = g.pred - g.y_true
        cap = float(g.capacity.iloc[0])
        denom = np.abs(g.y_true).sum()
        rows.append(
            dict(
                site_id=site,
                RMSE=np.sqrt(np.mean(err ** 2)),
                nRMSE=np.sqrt(np.mean(err ** 2)) / cap,
                MAE=np.mean(np.abs(err)),
                WAPE=np.abs(err).sum() / denom if denom > 0 else np.nan,
                R2=r2_score(g.y_true, g.pred),
                N=len(g),
            )
        )
    site_df = pd.DataFrame(rows)
    macro = (
        site_df[["RMSE", "nRMSE", "MAE", "WAPE", "R2"]]
        .mean()
        .to_frame()
        .T
    )
    return site_df, macro


def origin_loss(df):
    x = (
        df[df.eval_flag.eq(1)].copy()
        if "eval_flag" in df.columns
        else df.copy()
    )
    x["loss"] = ((x.pred - x.y_true) / x.capacity) ** 2
    return x.groupby(["site_id", "origin"], as_index=False).loss.mean()


def moving_block_bootstrap(a, b, block=28, reps=1000, seed=2026):
    """Site-stratified, noncircular blocks of paired origin losses."""
    d = a.merge(b, on=["site_id","origin"], suffixes=("_a","_b"), validate="one_to_one")
    if len(d) != len(a) or len(d) != len(b) or d.empty:
        raise ValueError("Both models must have exactly the same origins.")
    d["delta"] = d.loss_a - d.loss_b
    rng = np.random.default_rng(seed)
    observed, draws = [], []
    for _, g in d.groupby("site_id"):
        v = g.sort_values("origin")["delta"].to_numpy()
        n = len(v)
        if not 1 <= block <= n:
            raise ValueError("Block length must fit within each site.")
        k, rem = divmod(n, block)
        cs = np.r_[0., v.cumsum()]
        ix = rng.integers(0, n-block+1, size=(reps,k))
        total = (cs[ix+block] - cs[ix]).sum(axis=1)
        if rem:
            ix = rng.integers(0, n-block+1, size=reps)
            total += cs[ix+rem] - cs[ix]
        observed.append(v.mean())
        draws.append(total/n)
    lo, hi = np.quantile(np.mean(draws,axis=0), [.025,.975])
    return float(np.mean(observed)), float(lo), float(hi)
