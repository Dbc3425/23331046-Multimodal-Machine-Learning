"""Command-line interface for local document and image collections."""
import argparse
import json
import os
import sqlite3
from pathlib import Path


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(os.getenv("MM_DB", ".library/index.sqlite3")))
    sub = cli.add_subparsers(dest="cmd", required=True)
    for cmd in ("index_papers", "index_images", "add_paper", "organize_papers",
                "search_paper", "search_image"):
        p = sub.add_parser(cmd)
        if cmd.startswith("search"):
            p.add_argument("query")
            p.add_argument("-k", "--top-k", type=int, default=5)
            p.add_argument("--files-only", action="store_true")
        else:
            p.add_argument("path", type=Path)
        if cmd in {"add_paper", "organize_papers"}:
            p.add_argument("--topics", required=True)
            p.add_argument("--dest", type=Path)
            p.add_argument("--dry-run", action="store_true")
        p.add_argument("--json", action="store_true")
        p.add_argument("--html", type=Path, help="Save a local results page")
    return cli


def execute(lib, args):
    from assistant.library import parse_topics
    cmd = args.cmd
    kind = "image" if "image" in cmd else "paper"
    if cmd.startswith("search"):
        hits = lib.search(kind, args.query, args.top_k)
        return [h["path"] for h in hits] if args.files_only else hits
    if args.path.is_symlink():
        raise ValueError("Choose a regular path, not a symlink")
    source = args.path.expanduser().resolve(strict=True)
    if cmd.startswith("index"):
        return lib.index(source, kind)
    if cmd == "add_paper" and (not source.is_file() or source.suffix.lower() != ".pdf"):
        raise ValueError("Expected a PDF file")
    if cmd == "organize_papers" and not source.is_dir():
        raise NotADirectoryError(source)
    return lib.organize(source, parse_topics(args.topics),
                        args.dest.expanduser().resolve() if args.dest else None, args.dry_run)


def main():
    cli = parser()
    args = cli.parse_args()
    from assistant.library import Library
    try:
        lib = Library(args.db.expanduser())
        try:
            result = execute(lib, args)
        finally:
            lib.close()
        if args.html:
            from assistant.view import write_html
            write_html(args.html, args.cmd, getattr(args, "query", ""), result)
        if args.json or isinstance(result, dict):
            print(json.dumps(result, indent=2, ensure_ascii=False))
        elif args.files_only:
            for path in result:
                print(path)
        elif not result:
            print("No results. Index the collection first.")
        else:
            for i, hit in enumerate(result, 1):
                print(f"{i}. {hit['score']:.5f}  {hit['path']}")
                if "page" in hit:
                    print(f"   p.{hit['page']}  {hit['snippet']}")
        return int(isinstance(result, dict) and bool(result.get("errors")))
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
