"""Сводка по out/series.csv: сколько серий со сменой уровня, начальным участком, периодичностью."""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
d = pd.read_csv(OUT / "series.csv")
d["sig"] = d.ls_fap < 1e-3
d["init"] = (d.first_cp <= 0.1 * d.n) & (d.first_vs_rest.abs() >= 0.05)

g = d.groupby("job")
s = pd.DataFrame({
    "серий": g.size(),
    "итераций": g.n.median().astype(int),
    "длит_мс": (g.span.median() * 1e3).where(g.by_time.all()).round(1),
    "есть_смена_≥5%_%": (g.n_cp_big.apply(lambda x: (x > 0).mean()) * 100).round(1),
    "смен_≥3%_медиана": g.n_cp.median(),
    "смен_≥3%_p90": g.n_cp.quantile(0.9),
    "нач_участок_%": (g.init.mean() * 100).round(1),
    "период_FAP<1e-3_%": (g.sig.mean() * 100).round(1),
})
pd.set_option("display.width", 200)
print(s.to_string())

print("\nПо средам и типу пары (все задания):")
print((d.groupby(["job", "env", "same_node"]).agg(
    n=("n", "size"), cp5=("n_cp_big", lambda x: round((x > 0).mean() * 100, 1)),
    per=("sig", lambda x: round(x.mean() * 100, 1)))).to_string())

print("\nЧастоты значимых пиков (по времени, Гц):")
sig_t = d[d.sig & d.by_time]
if len(sig_t):
    h, e = np.histogram(np.log10(sig_t.ls_freq), bins=20)
    for c, a, b in zip(h, e[:-1], e[1:]):
        print(f"  {10**a:9.0f}–{10**b:9.0f} Гц: {c}")
print("\nПериоды значимых пиков (по номеру итерации), итераций:")
sig_i = d[d.sig & ~d.by_time]
if len(sig_i):
    per = 1 / sig_i.ls_freq
    print(per.describe().round(1).to_string())
    print(per.round(0).value_counts().head(15).to_string())
d.to_csv(OUT / "series_flags.csv", index=False)
