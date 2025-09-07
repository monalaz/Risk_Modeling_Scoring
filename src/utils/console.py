from __future__ import annotations
from pathlib import Path
from .. import config

# rich opsiyonel
USE_RICH = False
try:
    from rich.console import Console
    from rich.table import Table
    from rich import box
    console = Console()
    USE_RICH = bool(config.USE_RICH)
except Exception:
    console = None

def rel(p: str | Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(config.PROJECT_ROOT))
    except Exception:
        root = str(config.PROJECT_ROOT)
        s = str(p)
        return s.replace(root + "\\", "").replace(root + "/", "")

def section(title: str):
    if USE_RICH:
        console.rule(f"[bold]{title}")
    else:
        print("\n" + "="*80 + f"\n{title}\n" + "="*80)

def info(msg: str):
    if USE_RICH:
        console.print(f"[green][INFO][/green] {msg}")
    else:
        print(f"[INFO] {msg}")

def kv(label: str, value: str):
    if USE_RICH:
        console.print(f"[cyan]{label}[/cyan] {value}")
    else:
        print(f"{label} {value}")

def print_df(df, title: str | None = None, max_rows: int | None = None):
    max_rows = max_rows or getattr(config, "MAX_ROWS_PRINT", 10)
    if USE_RICH:
        table = Table(show_header=True, header_style="bold", box=box.SIMPLE)
        if title:
            console.print(f"\n[bold]{title}[/bold]")
        for c in df.columns:
            table.add_column(str(c))
        sample = df if len(df) <= max_rows else df.head(max_rows)
        for _, row in sample.iterrows():
            table.add_row(*(str(x) for x in row))
        console.print(table)
        if len(df) > max_rows:
            info(f"(first {max_rows} rows shown)")
    else:
        if title: print(title)
        print(df.head(max_rows).to_string(index=False))
