from __future__ import annotations

import sys

from core.cli import run_cli
from core.console import get_console


if __name__ == "__main__":
    try:
        raise SystemExit(run_cli())
    except KeyboardInterrupt:
        get_console().print("\n[yellow]Cancelled.[/yellow]")
        raise SystemExit(130)
    except SystemExit:
        raise
    except Exception as exc:
        if "--debug" in sys.argv:
            raise
        get_console().print(f"[red]Error:[/red] {exc}")
        raise SystemExit(1)
