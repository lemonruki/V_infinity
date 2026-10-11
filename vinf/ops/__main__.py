# -*- coding: utf-8 -*-
"""CLI：python -m vinf.ops run <job> [--dry-run] | register [--dry-run] [--auth <word>]"""
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 4
    cmd = argv[0]
    if cmd == "run":
        if len(argv) < 2 or argv[1] in ("-h", "--help"):
            print("用法: python -m vinf.ops run <job> [--dry-run]")
            return 4
        from .jobs import JOBS
        from .runner import run_job
        job = argv[1]
        if job not in JOBS:
            print(f"未知 job: {job}；可用: {', '.join(JOBS)}")
            return 4
        return run_job(JOBS[job], dry_run="--dry-run" in argv[2:])
    if cmd == "sector-backfill":
        from .jobs import run_sector_backfill
        run_sector_backfill()
        return 0
    if cmd == "register":
        from .runner import register_commands
        dry = "--dry-run" in argv or len(argv) == 1
        auth = None
        if "--auth" in argv:
            auth = argv[argv.index("--auth") + 1]
        only = None
        if "--only" in argv:
            i = argv.index("--only") + 1
            only = []
            while i < len(argv) and not argv[i].startswith("--"):
                only.append(argv[i])
                i += 1
        return register_commands(dry_run=dry, auth=auth, only=only)
    print(f"未知子命令: {cmd}")
    return 4


if __name__ == "__main__":
    sys.exit(main())
