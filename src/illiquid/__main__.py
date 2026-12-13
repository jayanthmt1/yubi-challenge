"""CLI: `python -m illiquid run | real | value | simulate` (add -h for options)."""
import argparse
import time

from pathlib import Path

from illiquid import data_io, engine, page, pipeline, real_data
from illiquid.simulate import make_market


def main() -> None:
    p = argparse.ArgumentParser(prog="illiquid")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate market -> fit -> calibrate -> decide -> report")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--out", default="reports")
    v = sub.add_parser("value", help="price every bond in a folder of bonds.csv, trades.csv, curve.csv")
    v.add_argument("--data", required=True)
    v.add_argument("--out", default="reports/valuations.csv")
    v.add_argument("--c-over", type=float, default=pipeline.C_OVER, help="cost per point of valuing too high")
    v.add_argument("--c-under", type=float, default=pipeline.C_UNDER, help="cost per point of valuing too low")
    x = sub.add_parser("real", help="backtest on real US corporate bond trades")
    x.add_argument("--data", default="data/real")
    x.add_argument("--out", default="reports/real_data.md")
    s = sub.add_parser("simulate", help="write a simulated market in the same CSV format")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.cmd == "run":
        pipeline.run(seed=args.seed, out_dir=args.out)
    elif args.cmd == "real":
        text = real_data.render(real_data.run(args.data))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(text[text.index("## average"):] + f"\nall years -> {args.out}")
    elif args.cmd == "simulate":
        data_io.write_market(make_market(args.seed), args.out)
    else:
        try:
            out = engine.value_market(data_io.load_market(args.data), c_under=args.c_under, c_over=args.c_over)
        except (ValueError, FileNotFoundError) as e:
            p.exit(2, f"error: {e}\n")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False, float_format="%.4f")
        html = Path(args.out).with_suffix(".html")
        html.write_text(page.render(out, args.c_under, args.c_over))
        print(out.head(8).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        if alert := engine.market_alert(out.attrs["recent_misses"]):
            print(alert.upper().split(":")[0] + ":" + alert.split(":", 1)[1])
        if out.attrs["recent_misses"] is None:
            print("Market alert unavailable: it needs 50 trades in the last 3 trading days")
        if out.attrs["feed_alert"]:
            print(out.attrs["feed_alert"].replace("Trade data alert", "TRADE DATA ALERT"))
        print(f"{(out.status == 'OK').sum()} of {len(out)} bonds valued, {out.warning.str.startswith('CHECK').sum()} with an unusual last trade to check, {(out.evidence == 'WEAK').sum()} with weak evidence, {out.status.isin(['NEWS_SINCE_LAST_TRADE', 'ISSUER_DEFAULT']).sum()} withheld after issuer news -> {args.out} (open {html} in a browser)")
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
