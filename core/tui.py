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
            ("highlighted", "noreverse"),
            ("selected", "noreverse"),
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


def hardware_card(
    hardware,
    cpu_usage: float | None = None,
    load_avg=None,
    speed_test=None,
    disks=None,
    model_summaries=None,
    network_sample=None,
) -> Panel:
    table = Table.grid(padding=(0, 1))
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["text"])

    table.add_row("CPU cores", str(hardware.cpu_cores))
    if cpu_usage is not None:
        bar = _inline_bar(cpu_usage / 100.0, width=20)
        usage_line = Text.assemble(
            (bar + "  ", _bar_color(cpu_usage / 100.0)),
            (f"{cpu_usage:.0f}%", THEME["text"]),
        )
        table.add_row("CPU usage", usage_line)
    if load_avg is not None:
        load_text = f"{load_avg[0]:.2f}  {load_avg[1]:.2f}  {load_avg[2]:.2f}"
        table.add_row("Load avg", Text(f"{load_text}  (1/5/15 min)", style=THEME["muted_name"]))
    table.add_row("System RAM", f"{hardware.ram_gb:.1f} GiB")

    if not hardware.gpus:
        table.add_row("GPU", Text("none detected", style=THEME["warn_name"]))
    else:
        total_mb = sum(gpu.total_memory_mb for gpu in hardware.gpus)
        free_mb = sum(gpu.total_memory_mb - gpu.used_memory_mb for gpu in hardware.gpus)
        used_mb = total_mb - free_mb
        total_fraction = used_mb / total_mb if total_mb else 0.0
        total_bar = _inline_bar(total_fraction, width=20)
        vram_line = Text.assemble(
            (total_bar + "  ", _bar_color(total_fraction)),
            (f"{free_mb / 1024:.1f}", f"bold {THEME['success_name']}"),
            (f" / {total_mb / 1024:.1f} GiB free", THEME["muted_name"]),
            (f"  \u2022  {len(hardware.gpus)} GPUs", THEME["muted_name"]),
        )
        table.add_row("Total VRAM", vram_line)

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

    if network_sample is not None:
        from core.network import format_rate

        down_arrow = glyph("\u2193", "v")
        up_arrow = glyph("\u2191", "^")
        rate_line = Text.assemble(
            (f"{down_arrow} ", THEME["success_name"]),
            (format_rate(network_sample.rx_bps), THEME["text"]),
            ("   ", ""),
            (f"{up_arrow} ", THEME["accent_name"]),
            (format_rate(network_sample.tx_bps), THEME["text"]),
        )
        table.add_row("Network rate", rate_line)

    if speed_test is not None:
        if speed_test.error:
            net_line = Text(speed_test.error, style=THEME["danger_name"])
        else:
            net_line = Text.assemble(
                (f"{speed_test.mbps_down:.0f} Mbps", f"bold {THEME['success_name']}"),
                (
                    f"   ({speed_test.bytes_read / (1024*1024):.0f} MiB in {speed_test.elapsed_s:.1f}s)",
                    THEME["muted_name"],
                ),
            )
        table.add_row("Downlink", net_line)

    if disks:
        for disk in disks:
            frac = disk.used_fraction
            bar = _inline_bar(frac, width=20)
            row = Text.assemble(
                (bar + "  ", _bar_color(frac)),
                (f"{disk.free_bytes / (1024**3):.0f}", f"bold {THEME['success_name']}"),
                (f" / {disk.total_bytes / (1024**3):.0f} GiB free", THEME["muted_name"]),
                (f"  \u2022 {disk.path}", THEME["muted_name"]),
            )
            label = f"Disk {disk.label}"
            table.add_row(label, row)

    if model_summaries:
        from core.cache_inventory import format_bytes

        for idx, summary in enumerate(model_summaries):
            if summary.is_downloaded:
                mark = Text(glyph("\u2714", "v"), style=f"bold {THEME['success_name']}")
                status = Text.assemble(
                    (mark.plain + "  ", f"bold {THEME['success_name']}"),
                    (f"{summary.label}", f"bold {THEME['primary_name']}"),
                    (f"   {format_bytes(summary.downloaded_bytes)}", THEME["text"]),
                    (f"   (est {summary.estimated_gb:.0f} GiB)", THEME["muted_name"]),
                )
            else:
                status = Text.assemble(
                    (glyph("\u25cb", "o") + "  ", THEME["muted_name"]),
                    (f"{summary.label}", f"bold {THEME['muted_name']}"),
                    (f"   not downloaded", THEME["muted_name"]),
                    (f"   (est {summary.estimated_gb:.0f} GiB)", THEME["muted_name"]),
                )
            label = "Models" if idx == 0 else ""
            table.add_row(label, status)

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
    tracing_mode = "live layer tracing" if config.enable_live_layer_tracing else "static placement snapshot"
    table.add_row("Placement", tracing_mode)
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


def live_hardware_panel(
    hardware,
    selected_gpus: Iterable[int] = (),
    network=None,
    cpu_usage: float | None = None,
    ram_usage=None,
    placement_lines: Iterable[str] = (),
) -> Panel:
    selected_set = set(selected_gpus or [])
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column()

    if hardware:
        cpu_title = Text.assemble(
            ("CPU ", f"bold {THEME['primary_name']}"),
            (f"{hardware.cpu_cores} cores", THEME["text"]),
        )
        table.add_row(cpu_title)

        if cpu_usage is not None:
            cpu_fraction = max(0.0, min(cpu_usage / 100.0, 1.0))
            cpu_bar = _inline_bar(cpu_fraction, width=20)
            cpu_line = Text.assemble(
                ("  ", ""),
                (cpu_bar, _bar_color(cpu_fraction)),
                (f"  {cpu_usage:.0f}%", THEME["text"]),
            )
            table.add_row(cpu_line)

        if ram_usage is not None:
            ram_bar = _inline_bar(ram_usage.used_fraction, width=20)
            ram_line = Text.assemble(
                ("  ", ""),
                (ram_bar, _bar_color(ram_usage.used_fraction)),
                (f"  {ram_usage.used_gb:.1f}", THEME["text"]),
                (f" / {ram_usage.total_gb:.1f} GiB RAM", THEME["muted_name"]),
            )
        else:
            ram_line = Text.assemble(
                ("  RAM ", THEME["muted_name"]),
                (f"{hardware.ram_gb:.1f} GiB total", THEME["muted_name"]),
            )
        table.add_row(ram_line)

    if not hardware or not hardware.gpus:
        table.add_row(Text("No NVIDIA GPU detected", style=THEME["warn_name"]))
        if network is not None:
            table.add_row(_network_row(network))
        return chrome_panel(table, title="Hardware", border_style=THEME["muted_name"])

    if selected_set:
        gpus_to_show = [gpu for gpu in hardware.gpus if gpu.index in selected_set]
    else:
        gpus_to_show = list(hardware.gpus)

    if hardware:
        table.add_row(Text(""))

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

    placement_lines = list(placement_lines or [])
    if placement_lines:
        table.add_row(Text("Model placement", style=f"bold {THEME['primary_name']}"))
        for line in placement_lines:
            table.add_row(Text.assemble(("  ", ""), (line, THEME["muted_name"])))
        table.add_row(Text(""))

    if network is not None:
        table.add_row(_network_row(network))

    return chrome_panel(table, title="Hardware", border_style=THEME["primary_name"])


def _network_row(network) -> Text:
    from core.network import format_rate

    down_arrow = glyph("\u2193", "v")
    up_arrow = glyph("\u2191", "^")
    return Text.assemble(
        ("  net  ", f"bold {THEME['primary_name']}"),
        (f"{down_arrow} ", THEME["success_name"]),
        (format_rate(network.rx_bps), THEME["text"]),
        ("   ", ""),
        (f"{up_arrow} ", THEME["accent_name"]),
        (format_rate(network.tx_bps), THEME["text"]),
    )


def models_panel(summaries, claimed_bytes: int, total_bytes: int) -> Panel:
    from core.cache_inventory import format_bytes

    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(ratio=1)
    table.add_column(justify="right", no_wrap=True)
    table.add_column(justify="right", no_wrap=True)
    table.add_column(width=22)

    table.add_row(
        Text("model", style=f"bold {THEME['muted_name']}"),
        Text("repos", style=f"bold {THEME['muted_name']}"),
        Text("on disk", style=f"bold {THEME['muted_name']}"),
        Text("estimated", style=f"bold {THEME['muted_name']}"),
        Text("", style=""),
    )

    for summary in summaries:
        frac = summary.download_fraction
        bar = _inline_bar(frac, width=18)
        bar_color = THEME["success_name"] if summary.is_downloaded else THEME["muted_name"]
        downloaded_text = format_bytes(summary.downloaded_bytes) if summary.is_downloaded else "-"
        estimated_text = f"{summary.estimated_gb:.1f} GiB" if summary.estimated_gb else "?"
        repos_short = ", ".join(entry.repo_id.split("/")[-1] for entry in summary.entries) if summary.entries else Text("(none downloaded)", style=THEME["muted_name"])
        table.add_row(
            Text(summary.label, style=f"bold {THEME['primary_name']}"),
            Text(repos_short) if isinstance(repos_short, str) else repos_short,
            Text(downloaded_text, style=THEME["text"] if summary.is_downloaded else THEME["muted_name"]),
            Text(estimated_text, style=THEME["muted_name"]),
            Text.assemble((bar, bar_color)),
        )

    footer = Text.assemble(
        ("total cache: ", THEME["muted_name"]),
        (format_bytes(total_bytes), f"bold {THEME['primary_name']}"),
        ("   \u2022   ", THEME["muted_name"]),
        ("registered models: ", THEME["muted_name"]),
        (format_bytes(claimed_bytes), f"bold {THEME['accent_name']}"),
    )

    return chrome_panel(
        Group(table, Text(""), footer),
        title="Model Cache",
        border_style=THEME["primary_name"],
    )


def qwen_build_guide_panel(entries, runnable_status_text: str = "works in app now") -> Panel:
    """Render the Qwen Build Guide as a reference table.

    `entries` is an iterable of `QwenBuildGuideEntry`-shaped objects with `label`,
    `approx_size`, `status`, `repo_id`, and `summary` fields.
    """
    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["muted_name"], no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(ratio=1)

    for entry in entries:
        is_runnable = entry.status == runnable_status_text
        status_style = f"bold {THEME['success_name']}" if is_runnable else THEME["warn_name"]
        label_text = Text(entry.label, style=f"bold {THEME['primary_name']}" if is_runnable else f"bold {THEME['muted_name']}")
        size_text = Text(entry.approx_size, style=THEME["muted_name"])
        status_text = Text(entry.status, style=status_style)
        body_lines = [
            Text(entry.repo_id, style=f"bold {THEME['accent_name']}" if is_runnable else THEME["muted_name"]),
            Text(entry.summary, style=THEME["muted_name"]),
        ]
        table.add_row(label_text, size_text, status_text, Group(*body_lines))
        table.add_row(Text(""), Text(""), Text(""), Text(""))

    footer = Text(
        "HF-curated size hints. Rows marked 'works in app now' are selectable here; other rows still need the listed backend or a compatible task.",
        style=f"italic {THEME['muted_name']}",
    )
    return chrome_panel(
        Group(table, footer),
        title="Qwen Build Guide",
        border_style=THEME["primary_name"],
    )


def disk_shortage_panel(label: str, estimated_bytes: int, free_bytes: int, cache_path: Path | str) -> Panel:
    from core.cache_inventory import format_bytes

    shortage = max(estimated_bytes - free_bytes, 0)
    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column(style=THEME["text"])

    table.add_row("model", Text(label, style=f"bold {THEME['accent_name']}"))
    table.add_row("needs", f"~{format_bytes(estimated_bytes)}")
    table.add_row("free", Text(format_bytes(free_bytes), style=THEME["warn_name"]))
    if shortage > 0:
        table.add_row("short by", Text(format_bytes(shortage), style=f"bold {THEME['danger_name']}"))
    table.add_row("cache at", Text(str(cache_path), style=THEME["muted_name"]))

    return chrome_panel(
        table,
        title="Not Enough Disk Space",
        border_style=THEME["danger_name"],
    )


def download_header(repo_id: str, bytes_done: int, bytes_total: int, rate_bps: float) -> Panel:
    from core.cache_inventory import format_bytes
    from core.network import format_rate

    fraction = bytes_done / bytes_total if bytes_total else 0.0
    bar = _inline_bar(fraction, width=40)
    eta = ""
    if rate_bps > 0 and bytes_total > bytes_done:
        remaining = bytes_total - bytes_done
        seconds = remaining / rate_bps
        eta = f"  \u2022  ETA {_format_duration(seconds)}"

    body = Group(
        Text.assemble(
            (repo_id, f"bold {THEME['primary_name']}"),
            (f"   {format_bytes(bytes_done)}", THEME["text"]),
            (f" / {format_bytes(bytes_total)}", THEME["muted_name"]),
        ),
        Text.assemble(
            (bar + "  ", _bar_color(fraction)),
            (f"{fraction * 100:5.1f}%", f"bold {THEME['primary_name']}"),
            (f"   \u2022   {format_rate(rate_bps)}", THEME["text"]),
            (eta, THEME["muted_name"]),
        ),
    )
    return chrome_panel(body, title="Downloading", border_style=THEME["accent_name"])


def _format_duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{m}m {s:02d}s"
    h, rem = divmod(seconds, 3600)
    m = rem // 60
    return f"{h}h {m:02d}m"


def speed_test_panel(result) -> Panel:
    from core.cache_inventory import format_bytes

    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {THEME['primary_name']}", no_wrap=True)
    table.add_column()
    table.add_row("download", f"{result.mbps_down:.1f} Mbps")
    table.add_row("bytes", format_bytes(result.bytes_read))
    table.add_row("elapsed", f"{result.elapsed_s:.1f} s")
    table.add_row("source", Text(result.source, style=THEME["muted_name"]))
    if result.error:
        table.add_row("error", Text(result.error, style=THEME["danger_name"]))
    return chrome_panel(table, title="Speed Test", border_style=THEME["accent_name"])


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
