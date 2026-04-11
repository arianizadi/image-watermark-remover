from __future__ import annotations

import threading
from typing import Optional

from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from core.console import get_console
from core.network import NetworkSampler
from core.types import PlacementProvider
from core.tui import (
    THEME,
    chrome_panel,
    live_hardware_panel,
    run_header,
    stage_table,
)


class NullProgress:
    def stage(self, message: str, detail: str = "") -> None:
        return None

    def set_items(self, total: int, label: str = "Items") -> None:
        return None

    def item_advance(self, advance: int = 1, detail: str = "") -> None:
        return None

    def set_steps(self, total: int, label: str = "Steps") -> None:
        return None

    def step_update(self, completed: int, detail: str = "") -> None:
        return None

    def set_placement_summary(self, lines: list[str]) -> None:
        return None

    def set_placement_provider(self, provider: PlacementProvider | None) -> None:
        return None

    def note(self, message: str) -> None:
        return None


class SuiteProgress:
    def __init__(
        self,
        title: str,
        subtitle: str = "",
        config=None,
        hardware=None,
        selected_gpus=(),
    ) -> None:
        self.console = get_console()
        self.title = title
        self.subtitle = subtitle
        self._config = config
        self._hardware = hardware
        self._selected_gpus = tuple(selected_gpus or ())
        self._stages: list[dict] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._refresh_thread: Optional[threading.Thread] = None
        self._live: Optional[Live] = None
        self._layout: Optional[Layout] = None
        self._narrow: bool = False
        self._net_sampler = NetworkSampler()
        self._placement_lines: list[str] = []
        self._placement_provider: PlacementProvider | None = None

        self._item_progress = Progress(
            SpinnerColumn(style=THEME["primary_name"]),
            TextColumn(
                "[bold " + THEME["primary_name"] + "]{task.fields[prefix]}[/] {task.description}"
            ),
            BarColumn(bar_width=None, complete_style=THEME["primary_name"]),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("{task.fields[detail]}"),
            console=self.console,
            transient=False,
            expand=True,
        )
        self._step_progress = Progress(
            SpinnerColumn(style=THEME["accent_name"]),
            TextColumn(
                "[bold " + THEME["accent_name"] + "]{task.fields[prefix]}[/] {task.description}"
            ),
            BarColumn(bar_width=None, complete_style=THEME["accent_name"]),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("{task.fields[detail]}"),
            console=self.console,
            transient=False,
            expand=True,
        )
        self._item_task_id: Optional[int] = None
        self._step_task_id: Optional[int] = None

    def __enter__(self) -> "SuiteProgress":
        self._item_task_id = self._item_progress.add_task(
            "waiting for work",
            total=1,
            completed=0,
            visible=False,
            prefix="items",
            detail="",
        )
        self._step_task_id = self._step_progress.add_task(
            "waiting for steps",
            total=1,
            completed=0,
            visible=False,
            prefix="steps",
            detail="",
        )

        self._narrow = self.console.size.width < 100
        self._layout = self._build_layout()
        self._refresh_layout_locked()

        self._live = Live(
            self._layout,
            console=self.console,
            refresh_per_second=8,
            transient=False,
            redirect_stdout=True,
            redirect_stderr=True,
        )
        self._live.start()

        self._stop_event.clear()
        self._refresh_thread = threading.Thread(
            target=self._refresh_loop, name="suite-progress-refresh", daemon=True
        )
        self._refresh_thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_event.set()
        if self._refresh_thread is not None:
            self._refresh_thread.join(timeout=1.0)
            self._refresh_thread = None
        try:
            if self._live is not None:
                self._live.stop()
        finally:
            self._live = None

    def stage(self, message: str, detail: str = "") -> None:
        with self._lock:
            if self._stages and self._stages[-1]["state"] == "active":
                self._stages[-1]["state"] = "done"
            self._stages.append({"state": "active", "message": message, "detail": detail})
        self._refresh_layout()

    def set_items(self, total: int, label: str = "Items") -> None:
        self._item_progress.update(
            self._item_task_id,
            total=max(total, 1),
            completed=0,
            description=label.lower(),
            visible=True,
            detail="",
        )

    def item_advance(self, advance: int = 1, detail: str = "") -> None:
        self._item_progress.update(self._item_task_id, advance=advance, detail=detail)

    def set_steps(self, total: int, label: str = "Steps") -> None:
        self._step_progress.update(
            self._step_task_id,
            total=max(total, 1),
            completed=0,
            description=label.lower(),
            visible=True,
            detail="",
        )

    def step_update(self, completed: int, detail: str = "") -> None:
        self._step_progress.update(self._step_task_id, completed=completed, detail=detail)

    def set_placement_summary(self, lines: list[str]) -> None:
        with self._lock:
            self._placement_lines = list(lines[:8])
        self._refresh_layout()

    def set_placement_provider(self, provider: PlacementProvider | None) -> None:
        with self._lock:
            self._placement_provider = provider
        self._refresh_layout()

    def note(self, message: str) -> None:
        if self._live is not None:
            self._live.console.print(f"[dim]{message}[/dim]")
        else:
            self.console.print(f"[dim]{message}[/dim]")

    def _build_layout(self) -> Layout:
        layout = Layout(name="root")
        footer = Group(self._item_progress, self._step_progress)
        if self._narrow:
            layout.split(
                Layout(name="header", size=5),
                Layout(name="stages", ratio=1, minimum_size=8),
                Layout(name="footer", size=7),
            )
        else:
            layout.split(
                Layout(name="header", size=5),
                Layout(name="body", ratio=1, minimum_size=8),
                Layout(name="footer", size=7),
            )
            layout["body"].split_row(
                Layout(name="stages", ratio=1),
                Layout(name="sidebar", ratio=1),
            )
        layout["header"].update(run_header(self.title, self.subtitle))
        layout["footer"].update(chrome_panel(footer, title="Progress", border_style=THEME["muted_name"]))
        return layout

    def _refresh_layout(self) -> None:
        with self._lock:
            self._refresh_layout_locked()

    def _refresh_layout_locked(self) -> None:
        if self._layout is None:
            return
        stage_panel = chrome_panel(
            stage_table(list(self._stages)),
            title="Pipeline",
            border_style=THEME["primary_name"],
        )
        try:
            self._layout["stages"].update(stage_panel)
        except KeyError:
            pass
        if not self._narrow:
            try:
                net_sample = self._net_sampler.sample()
            except Exception:
                net_sample = None
            try:
                from core.hardware import read_cpu_usage, read_ram_usage

                cpu_usage = read_cpu_usage(sample_ms=100)
                ram_usage = read_ram_usage()
            except Exception:
                cpu_usage = None
                ram_usage = None
            placement_lines = list(self._placement_lines)
            if self._placement_provider is not None:
                try:
                    placement_lines = list(self._placement_provider()[:8])
                except Exception:
                    placement_lines = list(self._placement_lines)
            try:
                self._layout["sidebar"].update(
                    live_hardware_panel(
                        self._current_hardware(),
                        self._selected_gpus,
                        network=net_sample,
                        cpu_usage=cpu_usage,
                        ram_usage=ram_usage,
                        placement_lines=placement_lines,
                    )
                )
            except KeyError:
                pass

    def _current_hardware(self):
        if self._hardware is None or self._config is None:
            return self._hardware
        try:
            from core.hardware import inspect_hardware

            return inspect_hardware(self._config)
        except Exception:
            return self._hardware

    def _refresh_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._refresh_layout()
            except Exception:
                pass
            interval = 0.5 if self._placement_provider is not None else 2.0
            self._stop_event.wait(interval)


def build_diffusers_callback(progress, total_steps: int, label: str):
    progress.set_steps(total_steps, label=label)

    def callback(*args):
        if len(args) == 4:
            _, step_index, _timestep, callback_kwargs = args
            progress.step_update(step_index + 1)
            return callback_kwargs
        if len(args) >= 3:
            step_index = args[0]
            progress.step_update(step_index + 1)
        return None

    return callback
