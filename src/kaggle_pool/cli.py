"""Command-line interface for kaggle-pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from kaggle_pool import __version__
from kaggle_pool.config import (
    account_has_creds,
    config_path,
    ensure_account_in_config,
    load_config,
    read_account_username,
    save_default_config,
)
from kaggle_pool.kaggle_driver import (
    check_account_health,
    get_kernel_logs,
    get_kernel_status,
    import_default_credentials,
    pull_kernel_output,
    save_account_credentials,
)
from kaggle_pool.models import AccelSpec
from kaggle_pool.pool import (
    list_jobs_with_refresh,
    resolve_job,
    run_doctor,
    submit_job,
)


def cmd_run(args: argparse.Namespace) -> int:
    accel = AccelSpec.parse(args.accel)
    src = Path(args.target).expanduser().resolve() if args.target else None
    if src is not None and not src.exists():
        print(f"[kaggle-pool] Path not found: {src}", file=sys.stderr)
        return 2
    if src is None and not args.sh:
        print("[kaggle-pool] Provide a .py/.ipynb/directory path or --sh '<command>'.", file=sys.stderr)
        return 2

    extra_args = list(args.extra or [])
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    res = submit_job(
        accel=accel,
        source_path=src,
        shell_cmd=args.sh,
        entrypoint=args.entry,
        extra_args=extra_args,
        job_name=args.name,
        pinned_account=args.account,
        datasets=args.dataset or [],
        timeout_s=args.timeout,
        internet=(False if args.no_internet else None),
        private=(False if args.public else None),
        wait=args.wait,
        poll_interval=args.poll,
        output_dir=Path(args.output).expanduser().resolve() if args.output else None,
        quiet=args.as_json,
    )
    if args.as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        if res.get("kernel_ref"):
            print("\n=== Kaggle Job Submitted ===")
            print(f"  Job ID      : {res['job_id']}")
            print(f"  Account     : {res['account']}")
            print(f"  Kernel Ref  : {res['kernel_ref']}")
            print(f"  Accelerator : {res['accelerator']}")
            print(f"  Status      : {res['status']}")
            if res.get("pulled"):
                print(f"  Output Dir  : {res['output_dir']}")
            if args.wait and res.get("logs"):
                print("\n--- Logs (tail) ---")
                lines = res["logs"].splitlines()
                print("\n".join(lines[-40:]))
            if not args.wait:
                jid = res["job_id"]
                print(f"\n  Next commands:")
                print(f"    kpool status {jid}")
                print(f"    kpool logs {jid}")
                print(f"    kpool pull {jid} -o ./out")
        else:
            print(f"[kaggle-pool] Failed: {res.get('error')}", file=sys.stderr)
    return 0 if res.get("ok") else 1


def cmd_status(args: argparse.Namespace) -> int:
    job = resolve_job(args.job)
    st = get_kernel_status(job.account, job.kernel_ref)
    if args.as_json:
        print(json.dumps({"job_id": job.job_id, "kernel_ref": job.kernel_ref, **st}, indent=2))
    else:
        print(f"{job.job_id} ({job.kernel_ref}, account={job.account}, accel={job.accelerator}) -> {st['status']}")
    return 0 if st.get("ok") else 1


def cmd_logs(args: argparse.Namespace) -> int:
    job = resolve_job(args.job)
    ok, text = get_kernel_logs(job.account, job.kernel_ref)
    if ok:
        if args.tail:
            lines = text.splitlines()
            print("\n".join(lines[-args.tail:]))
        else:
            print(text)
        return 0
    print(f"[kaggle-pool] Failed to fetch logs: {text}", file=sys.stderr)
    return 1


def cmd_pull(args: argparse.Namespace) -> int:
    job = resolve_job(args.job)
    dest = Path(args.output).expanduser().resolve()
    ok, out = pull_kernel_output(job.account, job.kernel_ref, dest)
    if ok:
        print(f"Downloaded outputs of '{job.job_id}' ({job.kernel_ref}) -> {dest}")
        if out:
            print(out)
        return 0
    print(f"[kaggle-pool] Pull failed: {out}", file=sys.stderr)
    return 1


def cmd_ps(args: argparse.Namespace) -> int:
    jobs = list_jobs_with_refresh(refresh=not args.no_refresh)
    if args.as_json:
        print(json.dumps([j.__dict__ for j in jobs], indent=2, ensure_ascii=False))
        return 0
    if not jobs:
        print("No tracked Kaggle jobs yet. Run `kpool run train.py --gpu t4x2`.")
        return 0
    print(f"{'JOB_ID':<28} {'ACCOUNT':<12} {'ACCEL':<9} {'STATUS':<12} {'KERNEL_REF'}")
    for j in jobs:
        print(f"{j.job_id:<28} {j.account:<12} {j.accelerator:<9} {j.status:<12} {j.kernel_ref}")
    return 0


def cmd_account(args: argparse.Namespace) -> int:
    sub = args.acct_cmd
    if sub == "import":
        dest = import_default_credentials(args.name)
        added = ensure_account_in_config(args.name)
        note = " (added to config.yaml)" if added else ""
        print(f"Imported Kaggle credentials -> account '{args.name}' ({dest}){note}")
        return 0
    if sub == "add":
        payload: dict = {}
        if getattr(args, "payload_stdin", False):
            raw = sys.stdin.read().strip()
            payload = json.loads(raw) if raw else {}
        elif getattr(args, "file", None):
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
        else:
            user = args.username or input("Kaggle username: ").strip()
            secret = input("Kaggle API key (or KGAT_ token): ").strip()
            payload = {"username": user, "key": secret}

        dest = save_account_credentials(
            args.name,
            username=payload.get("username"),
            key=payload.get("key"),
            token=payload.get("token"),
            kaggle_json=payload if ("username" in payload and "key" in payload) else None,
        )
        added = ensure_account_in_config(args.name)
        health = (
            {"ok": True, "skipped": True}
            if getattr(args, "no_check", False)
            else check_account_health(args.name, ssl_retries=load_config().defaults.ssl_retries)
        )
        out = {
            "ok": bool(health.get("ok")),
            "account": args.name,
            "username": read_account_username(args.name),
            "creds_saved": dest.exists(),
            "added_to_config": added,
            "error": health.get("error"),
        }
        if getattr(args, "as_json", False):
            print(json.dumps(out, indent=2))
        else:
            st = "OK" if out["ok"] else f"FAIL ({out['error']})"
            print(f"Saved Kaggle account '{args.name}' (user={out['username'] or '-'}) -> {st}")
        return 0 if out["ok"] else 1
    if sub == "list":
        cfg = load_config()
        if not cfg.accounts:
            print("No accounts configured. Run `kpool account import main`.")
            return 0
        print(f"{'ACCOUNT':<14} {'PRIO':<6} {'CREDS':<7} {'USERNAME':<20} {'STATUS'}")
        for a in cfg.accounts:
            has = account_has_creds(a.name)
            user = read_account_username(a.name) or "-"
            if args.fast:
                st_str = "-"
            else:
                h = check_account_health(a.name, ssl_retries=cfg.defaults.ssl_retries)
                st_str = "OK" if h["ok"] else f"FAIL ({h['error']})"
            print(f"{a.name:<14} {a.priority:<6} {'yes' if has else 'no':<7} {user:<20} {st_str}")
        return 0
    return 2


def cmd_doctor(args: argparse.Namespace) -> int:
    rep = run_doctor()
    if args.as_json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0
    print("=== kaggle-pool doctor ===")
    print(f"  kaggle CLI : {rep['kaggle_cli']}")
    print(f"  Config     : {config_path()}")
    print("\n  Accounts:")
    for a in rep["accounts"]:
        mark = "OK" if a["ok"] else "FAIL"
        detail = a["username"] if a["ok"] else a["error"]
        print(f"    [{mark:<4}] {a['name']:<14} | {detail}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    p = save_default_config(force=args.force)
    print(f"Config ready at {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kaggle-pool",
        description="Multi-account Kaggle GPU (T4 x2) / TPU (v5e-8) batch compute pool.",
    )
    p.add_argument("-V", "--version", action="version", version=f"kaggle-pool {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # run
    r = sub.add_parser("run", help="Submit a .py script, multi-file directory, .ipynb, or --sh command to Kaggle")
    r.add_argument("target", nargs="?", help="Path to .py file, .ipynb file, or project directory")
    r.add_argument("--sh", type=str, help="Run an inline shell command on Kaggle")
    r.add_argument("--entry", type=str, help="Entrypoint .py inside a project directory (default: main.py)")
    r.add_argument("--accel", "--gpu", dest="accel", type=str, default="t4x2", help="Accelerator: t4x2 (default), tpuv5e8, cpu")
    r.add_argument("-n", "--name", type=str, help="Custom job ID / slug prefix")
    r.add_argument("-a", "--account", type=str, help="Pin a specific account (default: auto-failover across pool)")
    r.add_argument("-d", "--dataset", action="append", help="Attach Kaggle dataset (user/slug), repeatable")
    r.add_argument("-t", "--timeout", type=int, default=None, help="Max runtime in seconds")
    r.add_argument("--wait", action="store_true", help="Wait until completion, print logs, and auto-pull if -o is set")
    r.add_argument("--poll", type=float, default=None, help="Poll interval seconds for --wait (default: 15)")
    r.add_argument("-o", "--output", type=str, help="Directory to download outputs into when --wait completes")
    r.add_argument("--no-internet", action="store_true", help="Disable internet in Kaggle container")
    r.add_argument("--public", action="store_true", help="Make kernel public (default: private)")
    r.add_argument("--json", dest="as_json", action="store_true")
    r.add_argument("extra", nargs=argparse.REMAINDER, help="Optional args forwarded to the Python entrypoint")
    r.set_defaults(func=cmd_run)

    # status
    st = sub.add_parser("status", help="Check job status")
    st.add_argument("job", help="Job ID or username/slug")
    st.add_argument("--json", dest="as_json", action="store_true")
    st.set_defaults(func=cmd_status)

    # logs
    lg = sub.add_parser("logs", help="Fetch job execution logs")
    lg.add_argument("job", help="Job ID or username/slug")
    lg.add_argument("--tail", type=int, help="Show only last N lines")
    lg.set_defaults(func=cmd_logs)

    # pull
    pl = sub.add_parser("pull", help="Download /kaggle/working outputs from a finished job")
    pl.add_argument("job", help="Job ID or username/slug")
    pl.add_argument("-o", "--output", type=str, default="./kaggle-output", help="Destination directory")
    pl.set_defaults(func=cmd_pull)

    # ps
    ps = sub.add_parser("ps", aliases=["ls"], help="List tracked Kaggle jobs")
    ps.add_argument("--no-refresh", action="store_true", help="Do not poll Kaggle API for non-terminal jobs")
    ps.add_argument("--json", dest="as_json", action="store_true")
    ps.set_defaults(func=cmd_ps)

    # account
    ac = sub.add_parser("account", help="Manage isolated Kaggle accounts")
    ac_sub = ac.add_subparsers(dest="acct_cmd", required=True)
    ac_imp = ac_sub.add_parser("import", help="Import default ~/.kaggle/credentials.json (or kaggle.json) into an isolated account")
    ac_imp.add_argument("name", help="Account name (e.g. main)")
    ac_add = ac_sub.add_parser("add", help="Add Kaggle credentials into an isolated account (0600)")
    ac_add.add_argument("name", help="Account name (e.g. main)")
    ac_add.add_argument("--username", type=str, default="", help="Kaggle username (interactive mode)")
    ac_add.add_argument("--file", type=str, default="", help="Path to kaggle.json")
    ac_add.add_argument("--payload-stdin", action="store_true", help="Read JSON credentials payload from stdin")
    ac_add.add_argument("--no-check", action="store_true", help="Skip live Kaggle API health check")
    ac_add.add_argument("--json", dest="as_json", action="store_true", help="JSON output")
    ac_ls = ac_sub.add_parser("list", help="List configured Kaggle accounts")
    ac_ls.add_argument("--fast", action="store_true", help="Skip API health check")
    ac.set_defaults(func=cmd_account)

    # doctor
    doc = sub.add_parser("doctor", help="Check Kaggle CLI and all accounts")
    doc.add_argument("--json", dest="as_json", action="store_true")
    doc.set_defaults(func=cmd_doctor)

    # init
    ini = sub.add_parser("init", help="Create starter ~/.config/kaggle-pool/config.yaml")
    ini.add_argument("--force", action="store_true")
    ini.set_defaults(func=cmd_init)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyError as exc:
        print(f"[kaggle-pool] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[kaggle-pool] Interrupted (remote Kaggle job continues running — use `kpool status` / `logs`).", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
