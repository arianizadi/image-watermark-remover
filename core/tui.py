from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from rich.align import Align
from rich.columns import Columns
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from core.console import get_console


@dataclass
class SessionState:
    inputs: list[str] = field(default_factory=list)
    input_count: int = 0
    media_kind: str = ""
    task_label: str = ""
    model_label: str = ""
    variant_label: str = ""
    gpus: list[int] = field(default_factory=list)
    status: str = "ready"


THEME = {
    "primary": "#5fd7ff",
    "primary_name": "cyan",
    "accent": "#ff5fd7",
    "accent_name": "magenta",
    "muted": "#808080",
    "muted_name": "dim",
    "success": "#87ff87",
    "success_name": "green",
    "warn": "#ffd75f",
    "warn_name": "yellow",
    "danger": "#ff5f5f",
    "danger_name": "red",
    "text": "#dadada",
    "fill_complete": "#5fd7ff",
    "fill_pulse": "#ff5fd7",
}


BANNER_LINES = (
    "  ▄▄▄▄  ▄▄ ▄▄  ▄▄▄▄  ▄▄▄▄▄  ▄▄▄▄",
    " █ ▀▀▀ █  █  █▀▀█ █   █ █▀▀▀",
    " ▀▀▀▀▀ ▀▀▀▀▀▀ ▀▀▀▀ ▀▀▀▀▀ ▀▀▀▀",
)


def is_interactive_tty() -> bool:
    if not sys.stdin.isatty():
        return False
    if not sys.stdout.isatty():
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return True


def supports_unicode() -> bool:
    encoding = (sys.stdout.encoding or "").lower()
    return "utf" in encoding


def glyph(unicode_char: str, ascii_fallback: str) -> str:
    return unicode_char if supports_unicode() else ascii_fallback


def get_questionary_style():
    try:
        from questionary import Style
    except ImportError:
        return None

    return Style(
        [
            ("qmark", f"fg:{THEME['primary']} bold"),
            ("question", "bold"),
            ("pointer", f"fg:{THEME['accent']} bold"),
            ("highlighted", f"fg:{THEME['primary']} bold"),
            ("selected", f"fg:{THEME['success']} bold"),
            ("separator", f"fg:{THEME['muted']}"),
            ("instruction", f"fg:{THEME['muted']} italic"),
            ("answer", f"fg:{THEME['primary']} bold"),
            ("text", ""),
            ("disabled", f"fg:{THEME['muted']} italic"),
        ]
    )


def banner() -> RenderableType:
    text = Text()
    text.append("  image / video suite\n", style=f"bold {THEME['primary_name']}")
    text.append("  local inference \u2022 pick a model \u2022 watch it run", style=THEME["muted_name"])
    return text


def section(title: str) -> Rule:
    return Rule(Text(title, style=f"bold {THEME['primary_name']}"), style=THEME["muted_name"])


def chrome_panel(
    renderable: RenderableType,
    title: str = "",
    border_style: str | None = None,
    subtitle: str | None = None,
) -> Panel:
    return Panel(
        renderable,
        title=Text(title, style=f"bold {THEME['primary_name']}") if title else None,
        subtitle=Text(subtitle, style=THEME["muted_name"]) if subtitle else None,
        border_style=border_style or THEME["primary_name"],
        padding=(1, 2),
    )


def hardware_card(hardware) -> Panel:
    table = Table.grid(padding=(0, 1))
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["text"])

    table.add_row("CPU cores", str(hardware.cpu_cores))
    table.add_row("System RAM", f"{hardware.ram_gb:.1f} GiB")

    if not hardware.gpus:
        table.add_row("GPU", Text("none detected", style=THEME["warn_name"]))
    else:
        for gpu in hardware.gpus:
            used_fraction = 0.0
            if gpu.total_memory_mb:
                used_fraction = gpu.used_memory_mb / gpu.total_memory_mb
            bar = _inline_bar(used_fraction)
            label = f"GPU {gpu.index}"
            detail = Text.assemble(
                (f"{gpu.name}\n", THEME["text"]),
                (bar + "  ", _bar_color(used_fraction)),
                (
                    f"{gpu.free_memory_gb:.1f} / {gpu.total_memory_gb:.1f} GiB free",
                    THEME["muted_name"],
                ),
                (f"  \u2022 util {gpu.utilization_gpu}%", THEME["muted_name"]),
            )
            table.add_row(label, detail)

    return chrome_panel(table, title="Hardware", border_style=THEME["primary_name"])


def inputs_card(current_inputs: list[str]) -> Panel:
    if not current_inputs:
        body: RenderableType = Text("no inputs selected yet", style=THEME["warn_name"])
    else:
        table = Table.grid(padding=(0, 1))
        table.add_column()
        arrow = glyph("\u203a", ">")
        for entry in current_inputs[:6]:
            path = Path(entry).expanduser()
            label = Text.assemble(
                (f"{arrow} ", THEME["accent_name"]),
                (str(entry), f"bold {THEME['primary_name']}"),
            )
            if path.exists():
                if path.is_dir():
                    try:
                        count = sum(1 for _ in path.iterdir())
                    except OSError:
                        count = 0
                    label.append(f"  ({count} entries)", style=THEME["muted_name"])
                else:
                    size_kb = path.stat().st_size / 1024.0
                    label.append(f"  ({size_kb:.0f} KiB)", style=THEME["muted_name"])
            else:
                label.append("  (missing)", style=THEME["warn_name"])
            table.add_row(label)
        if len(current_inputs) > 6:
            table.add_row(Text(f"... and {len(current_inputs) - 6} more", style=THEME["muted_name"]))
        body = table

    return chrome_panel(body, title="Current Input", border_style=THEME["accent_name"])


def config_card(config) -> Panel:
    table = Table.grid(padding=(0, 1))
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["text"])
    table.add_row("Cache", str(config.model_cache_dir or "default HF cache"))
    table.add_row("Output", str(config.default_output_dir))
    return chrome_panel(table, title="Paths", border_style=THEME["muted_name"])


def home_layout(config, hardware, current_inputs: list[str]) -> RenderableType:
    console = get_console()
    height = console.size.height
    if height < 28:
        return home_layout_compact(config, hardware, current_inputs)
    top = Align.left(banner())
    columns = Columns(
        [inputs_card(current_inputs), hardware_card(hardware)],
        expand=True,
        equal=True,
    )
    return Group(top, Text(""), columns, Text(""), config_card(config))


def home_layout_compact(config, hardware, current_inputs: list[str]) -> RenderableType:
    top = Align.left(banner())
    columns = Columns(
        [inputs_card(current_inputs), compact_hardware_card(hardware)],
        expand=True,
        equal=True,
    )
    return Group(top, Text(""), columns)


def compact_hardware_card(hardware) -> Panel:
    table = Table.grid(padding=(0, 1))
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["text"])

    table.add_row("CPU", f"{hardware.cpu_cores} cores  \u2022  {hardware.ram_gb:.0f} GiB RAM")

    if not hardware.gpus:
        table.add_row("GPU", Text("none detected", style=THEME["warn_name"]))
    else:
        free_count = sum(1 for g in hardware.gpus if (g.total_memory_mb - g.used_memory_mb) / max(g.total_memory_mb, 1) > 0.5)
        table.add_row(
            "GPUs",
            f"{len(hardware.gpus)}\u00d7 {hardware.gpus[0].name}  \u2022  {free_count} free",
        )
        total_used = sum(g.used_memory_mb for g in hardware.gpus)
        total_mb = sum(g.total_memory_mb for g in hardware.gpus)
        used_frac = total_used / max(total_mb, 1)
        bar = _inline_bar(used_frac, width=20)
        stats = Text.assemble(
            (bar + "  ", _bar_color(used_frac)),
            (f"{total_used / 1024:.0f} / {total_mb / 1024:.0f} GiB used", THEME["muted_name"]),
        )
        table.add_row("VRAM", stats)

    return chrome_panel(table, title="Hardware", border_style=THEME["primary_name"])


def status_header(state: SessionState) -> Panel:
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["text"], ratio=1)

    arrow = glyph("\u2192", "->")
    bullet = glyph("\u2022", "-")

    if state.input_count:
        table.add_row(
            "inputs",
            Text.assemble(
                (f"{state.input_count} {state.media_kind} file(s)", f"bold {THEME['success_name']}"),
                (f"  {bullet}  ", THEME["muted_name"]),
                (", ".join(state.inputs[:2]) + ("..." if len(state.inputs) > 2 else ""), THEME["muted_name"]),
            ),
        )
    elif state.inputs:
        table.add_row("inputs", Text(", ".join(state.inputs), style=THEME["muted_name"]))

    if state.task_label:
        parts: list[tuple[str, str]] = [(state.task_label, f"bold {THEME['primary_name']}")]
        if state.model_label:
            parts.append((f"  {arrow}  ", THEME["muted_name"]))
            parts.append((state.model_label, f"bold {THEME['accent_name']}"))
            if state.variant_label:
                parts.append((f"  [{state.variant_label}]", THEME["muted_name"]))
        table.add_row("task", Text.assemble(*parts))

    if state.gpus:
        table.add_row("gpus", Text(", ".join(f"GPU {g}" for g in state.gpus), style=THEME["text"]))

    if state.status and state.status != "ready":
        table.add_row("status", Text(state.status, style=THEME["warn_name"]))

    return chrome_panel(table, title="Session", border_style=THEME["accent_name"])


def redraw(renderable: RenderableType) -> None:
    console = get_console()
    console.clear()
    console.print(renderable)


def compact_home_with_status(config, hardware, state: SessionState) -> RenderableType:
    parts: list[RenderableType] = [Align.left(banner())]
    parts.append(Text(""))
    parts.append(status_header(state))
    parts.append(Text(""))
    parts.append(compact_hardware_card(hardware))
    return Group(*parts)


def run_header(title: str, subtitle: str = "") -> Panel:
    body = Text()
    body.append(title, style=f"bold {THEME['primary_name']}")
    if subtitle:
        body.append("\n")
        body.append(subtitle, style=THEME["muted_name"])
    return chrome_panel(body, title="Running", border_style=THEME["accent_name"])


def stage_table(stages: list[dict]) -> Table:
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column(width=2)
    table.add_column(ratio=1)
    table.add_column(justify="right", style=THEME["muted_name"])

    tick = glyph("\u2714", "v")
    bullet = glyph("\u25cf", "*")
    circle = glyph("\u25cb", "o")

    for stage in stages:
        state = stage["state"]
        if state == "done":
            mark = Text(tick, style=f"bold {THEME['success_name']}")
            label_style = THEME["text"]
        elif state == "active":
            mark = Text(bullet, style=f"bold {THEME['primary_name']}")
            label_style = f"bold {THEME['primary_name']}"
        else:
            mark = Text(circle, style=THEME["muted_name"])
            label_style = THEME["muted_name"]
        label = Text(stage["message"], style=label_style)
        detail = Text(stage.get("detail") or "", style=THEME["muted_name"])
        table.add_row(mark, label, detail)

    if not stages:
        table.add_row(Text(""), Text("warming up...", style=THEME["muted_name"]), Text(""))
    return table


def live_hardware_panel(hardware, selected_gpus: Iterable[int] = ()) -> Panel:
    selected_set = set(selected_gpus or [])
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column()

    if not hardware or not hardware.gpus:
        table.add_row(Text("CPU only", style=THEME["warn_name"]))
        return chrome_panel(table, title="Hardware", border_style=THEME["muted_name"])

    if selected_set:
        gpus_to_show = [gpu for gpu in hardware.gpus if gpu.index in selected_set]
    else:
        gpus_to_show = list(hardware.gpus)

    arrow = glyph("\u25b8", ">")
    for gpu in gpus_to_show:
        is_selected = gpu.index in selected_set
        marker = Text(f"{arrow} " if is_selected else "  ", style=THEME["accent_name"])
        title_line = Text.assemble(
            marker,
            (f"GPU {gpu.index} ", f"bold {THEME['primary_name']}"),
            (gpu.name, THEME["text"]),
        )
        table.add_row(title_line)

        used_fraction = 0.0
        if gpu.total_memory_mb:
            used_fraction = gpu.used_memory_mb / gpu.total_memory_mb
        bar = _inline_bar(used_fraction, width=20)
        stats = Text.assemble(
            ("  ", ""),
            (bar, _bar_color(used_fraction)),
            (f"  {gpu.used_memory_mb / 1024:.1f}", THEME["text"]),
            (f" / {gpu.total_memory_mb / 1024:.1f} GiB", THEME["muted_name"]),
        )
        table.add_row(stats)

        util_bar = _inline_bar(gpu.utilization_gpu / 100.0, width=20)
        util_line = Text.assemble(
            ("  ", ""),
            (util_bar, _bar_color(gpu.utilization_gpu / 100.0)),
            (f"  util {gpu.utilization_gpu}%", THEME["muted_name"]),
        )
        table.add_row(util_line)
        table.add_row(Text(""))

    return chrome_panel(table, title="Hardware", border_style=THEME["primary_name"])


def results_panel(result, manifest_path) -> Panel:
    table = Table.grid(padding=(0, 1))
    table.add_column(width=2)
    table.add_column(ratio=1)
    table.add_column(justify="right", style=THEME["muted_name"])

    bullet = Text(glyph("\u25cb", "*"), style=THEME["success_name"])

    if not result.output_paths:
        table.add_row(
            Text(glyph("\u26a0", "!"), style=THEME["warn_name"]),
            Text("no outputs produced", style=THEME["warn_name"]),
            Text(""),
        )
    else:
        for output_path in result.output_paths:
            size = ""
            try:
                size_bytes = Path(output_path).stat().st_size
                size = _format_size(size_bytes)
            except OSError:
                size = ""
            table.add_row(
                Text(glyph("\u2714", "v"), style=f"bold {THEME['success_name']}"),
                Text(str(output_path), style=THEME["text"]),
                Text(size, style=THEME["muted_name"]),
            )

    if manifest_path:
        table.add_row(
            Text(glyph("\u2630", "="), style=THEME["primary_name"]),
            Text(f"manifest: {manifest_path}", style=THEME["muted_name"]),
            Text(""),
        )

    for note in getattr(result, "notes", []) or []:
        table.add_row(
            Text(glyph("\u2022", "-"), style=THEME["accent_name"]),
            Text(note, style=THEME["muted_name"]),
            Text(""),
        )

    return chrome_panel(table, title="Results", border_style=THEME["success_name"])


def _inline_bar(fraction: float, width: int = 16) -> str:
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    full = glyph("\u2588", "#")
    empty = glyph("\u2591", "-")
    return full * filled + empty * (width - filled)


def _bar_color(fraction: float) -> str:
    if fraction >= 0.9:
        return THEME["danger_name"]
    if fraction >= 0.7:
        return THEME["warn_name"]
    return THEME["success_name"]


def _format_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size_bytes} B"
