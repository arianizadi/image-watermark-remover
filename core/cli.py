from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from rich.table import Table

from core import tui
from core.completion import (
    BackRequested,
    SelectOption,
    ask_checkbox,
    ask_path,
    ask_prompt_text,
    ask_select,
    ask_yes_no,
    press_to_continue,
)
from core.config import load_or_init_config
from core.console import get_console
from core.hardware import describe_gpu, inspect_hardware, recommend_gpu_ids
from core.locks import reserve_gpus
from core.progress import NullProgress, SuiteProgress
from core.prompts import load_template
from core.registry import build_registry, get_adapter_by_key, list_candidates
from core.runtime import ensure_output_dir, write_manifest
from core.tasks import TASKS, expand_inputs, get_candidate_tasks
from core.types import CandidateModel, RunRequest, TaskSpec


RECOMMENDED_MODEL_BY_TASK = {
    "watermark_remove": "qwen_image_edit",
    "image_edit": "qwen_image_edit",
    "image_composite_two_refs": "omnigen_composite",
    "identity_stylize": "instantid_identity",
    "image_to_video": "ltx23_video",
}


@dataclass
class PreparedRun:
    inputs: list[Path]
    media_kind: str
    task: str
    candidate: CandidateModel
    prompt: str
    template_key: str
    selected_gpus: list[int]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local modular image/video suite")
    parser.add_argument("inputs", nargs="*", help="Input file(s) or directory")
    parser.add_argument("--task", choices=sorted(TASKS), help="Task to run")
    parser.add_argument("--model", help="Model adapter key")
    parser.add_argument("--variant", help="Variant key for the selected model")
    parser.add_argument("--prompt", help="Override prompt text")
    parser.add_argument("--template", help="Prompt template key")
    parser.add_argument("--output-dir", help="Base output directory")
    parser.add_argument("--gpus", help="Comma-separated GPU ids to use")
    parser.add_argument("--force-gpu", action="store_true", help="Ignore suite GPU lock conflicts")
    parser.add_argument("--doctor", action="store_true", help="Print detected hardware and exit")
    parser.add_argument("--list-models", action="store_true", help="List registered models and exit")
    parser.add_argument("--debug", action="store_true", help="Show Python tracebacks on errors")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = get_console()
    interactive = sys.stdin.isatty() and not args.doctor and not args.list_models

    config = load_or_init_config(interactive=interactive)
    hardware = inspect_hardware(config)
    adapters = build_registry()

    if args.doctor:
        _print_doctor(config, hardware)
        return 0

    if args.list_models:
        _print_models(adapters)
        return 0

    if interactive and not args.inputs:
        return _run_interactive(args, config, hardware, adapters)

    prepared = _prepare_run(args, config, hardware, adapters, interactive=interactive)
    _execute_run(args, config, hardware, adapters, prepared)
    console.print("[green]Run complete.[/green]")
    return 0


def _redraw(config, hardware, state: tui.SessionState) -> None:
    console = get_console()
    console.clear()
    console.print(tui.compact_home_with_status(config, hardware, state))
    console.print()


def _run_interactive(args, config, hardware, adapters) -> int:
    console = get_console()
    current_inputs: list[str] = list(args.inputs) or ["./input"]
    _ensure_input_dir(current_inputs)

    with console.screen(hide_cursor=False):
        state = tui.SessionState(inputs=list(current_inputs))
        while True:
            try:
                hardware = inspect_hardware(config)
                _redraw(config, hardware, state)
                current_inputs = _choose_inputs(current_inputs, hardware, adapters, config, state)
                state.inputs = list(current_inputs)
                prepared = _prepare_run(
                    args,
                    config,
                    hardware,
                    adapters,
                    interactive=True,
                    raw_inputs=current_inputs,
                    state=state,
                )
            except BackRequested:
                state = tui.SessionState(inputs=list(current_inputs))
                continue
            except RuntimeError as exc:
                _redraw(config, hardware, state)
                console.print(
                    tui.chrome_panel(str(exc), title="Setup Problem", border_style=tui.THEME["warn_name"])
                )
                press_to_continue()
                continue

            try:
                _execute_run(args, config, hardware, adapters, prepared)
            except Exception as exc:
                console.print(
                    tui.chrome_panel(str(exc), title="Run Failed", border_style=tui.THEME["danger_name"])
                )
                state.status = "failed"
                action = ask_select(
                    title="Next Action",
                    prompt="What now?",
                    options=[
                        SelectOption("retry", "Retry run", "Try the same task again"),
                        SelectOption("inputs", "Change inputs", "Go back to input selection"),
                        SelectOption("quit", "Quit", "Exit the suite"),
                    ],
                    default_index=0,
                )
                if action == "quit":
                    return 1
                if action == "inputs":
                    state = tui.SessionState(inputs=list(current_inputs))
                    continue
            else:
                state.status = "complete"
                action = ask_select(
                    title="Run Complete",
                    prompt="What next?",
                    options=[
                        SelectOption("again", "Start another run", "Go back to input selection"),
                        SelectOption("quit", "Quit", "Exit the suite"),
                    ],
                    default_index=0,
                )
                if action == "quit":
                    return 0
                state = tui.SessionState(inputs=list(current_inputs))
                hardware = inspect_hardware(config)


def _prepare_run(
    args,
    config,
    hardware,
    adapters,
    interactive: bool,
    raw_inputs: list[str] | None = None,
    state: tui.SessionState | None = None,
) -> PreparedRun:
    resolved_inputs = raw_inputs if raw_inputs is not None else list(args.inputs)
    inputs, media_kind = expand_inputs(resolved_inputs)
    candidate_tasks = get_candidate_tasks(len(inputs), media_kind)
    if not candidate_tasks:
        raise RuntimeError(f"No tasks match {len(inputs)} {media_kind} input(s).")

    if state is not None:
        state.input_count = len(inputs)
        state.media_kind = media_kind
        if interactive:
            _redraw(config, hardware, state)

    task = args.task or _prompt_for_task(candidate_tasks, interactive)
    candidates, hidden = list_candidates(task, hardware, config, adapters)
    if not candidates:
        hidden_text = "\n".join(f"- {item}" for item in hidden) if hidden else "- no adapters registered"
        raise RuntimeError(f"No runnable models for task '{task}'.\n{hidden_text}")

    if state is not None:
        state.task_label = TASKS[task].label
        if interactive:
            _redraw(config, hardware, state)

    selected_candidate = _choose_candidate(
        args_model=args.model,
        args_variant=args.variant,
        task=task,
        candidates=candidates,
        interactive=interactive,
    )
    adapter = get_adapter_by_key(adapters, selected_candidate.model_key)

    if state is not None:
        state.model_label = selected_candidate.label
        state.variant_label = selected_candidate.variant.label
        if interactive:
            _redraw(config, hardware, state)

    template_key = args.template or adapter.get_default_template_key(task)
    template = load_template(task, template_key)
    prompt = args.prompt or _prompt_for_prompt(template.contents, interactive)

    if state is not None and interactive:
        _redraw(config, hardware, state)

    selected_gpus = _resolve_gpu_selection(
        hardware=hardware,
        config=config,
        candidate=selected_candidate,
        raw_gpu_arg=args.gpus,
        interactive=interactive,
        state=state,
    )

    if state is not None:
        state.gpus = list(selected_gpus)

    return PreparedRun(
        inputs=inputs,
        media_kind=media_kind,
        task=task,
        candidate=selected_candidate,
        prompt=prompt,
        template_key=template.key,
        selected_gpus=selected_gpus,
    )


def _execute_run(args, config, hardware, adapters, prepared: PreparedRun) -> None:
    adapter = get_adapter_by_key(adapters, prepared.candidate.model_key)
    base_output_dir = Path(args.output_dir) if args.output_dir else config.default_output_dir
    output_dir = ensure_output_dir(base_output_dir, prepared.task)

    reporter = NullProgress()
    if sys.stdout.isatty():
        gpu_text = ",".join(str(gpu) for gpu in prepared.selected_gpus) if prepared.selected_gpus else "CPU"
        subtitle = f"{prepared.candidate.label} / {prepared.candidate.variant.label} | GPUs: {gpu_text}"
        progress_ctx = SuiteProgress(
            title=TASKS[prepared.task].label,
            subtitle=subtitle,
            config=config,
            hardware=hardware,
            selected_gpus=prepared.selected_gpus,
        )
    else:
        progress_ctx = None

    request = RunRequest(
        task=prepared.task,
        inputs=tuple(prepared.inputs),
        prompt=prepared.prompt,
        template_key=prepared.template_key,
        model_key=prepared.candidate.model_key,
        variant=prepared.candidate.variant,
        selected_gpus=tuple(prepared.selected_gpus),
        output_dir=output_dir,
        config=config,
        hardware=hardware,
        progress=reporter,
    )

    if progress_ctx is None:
        with reserve_gpus(tuple(prepared.selected_gpus), prepared.candidate.model_key, force=args.force_gpu):
            result = adapter.run(request)
            manifest_path = write_manifest(request, result)
    else:
        with progress_ctx as reporter:
            request = RunRequest(
                task=prepared.task,
                inputs=tuple(prepared.inputs),
                prompt=prepared.prompt,
                template_key=prepared.template_key,
                model_key=prepared.candidate.model_key,
                variant=prepared.candidate.variant,
                selected_gpus=tuple(prepared.selected_gpus),
                output_dir=output_dir,
                config=config,
                hardware=hardware,
                progress=reporter,
            )
            reporter.stage("Reserving GPU(s)")
            with reserve_gpus(tuple(prepared.selected_gpus), prepared.candidate.model_key, force=args.force_gpu):
                result = adapter.run(request)
                reporter.stage("Writing run manifest")
                manifest_path = write_manifest(request, result)

    console = get_console()
    console.print(tui.results_panel(result, manifest_path))


def _choose_inputs(current_inputs, hardware, adapters, config, state: tui.SessionState) -> list[str]:
    console = get_console()
    while True:
        _redraw(config, hardware, state)
        options = [
            SelectOption("set", "Set input path", "Choose a different folder or file set"),
            SelectOption("hardware", "View hardware", "Inspect CPU, RAM, and GPU availability"),
            SelectOption("models", "View models", "See registered adapters and fit estimates"),
            SelectOption("quit", "Quit", "Exit the suite"),
        ]
        if current_inputs:
            options.insert(1, SelectOption("reload", "Reload current input", "Rescan the current folder or files"))
        action = ask_select(
            title="Action Menu",
            prompt="Choose action",
            options=options,
            default_index=1 if current_inputs else 0,
        )
        if action == "quit":
            raise SystemExit(0)
        if action == "hardware":
            _redraw(config, hardware, state)
            console.print(tui.hardware_card(hardware))
            press_to_continue()
            continue
        if action == "models":
            _redraw(config, hardware, state)
            _print_models(adapters)
            press_to_continue()
            continue
        if action == "set":
            raw = ask_path(
                "Folder or file path(s)",
                default=current_inputs[0] if len(current_inputs) == 1 else "./input",
            ).strip()
            if not raw:
                continue
            current_inputs = shlex.split(raw)
            state.inputs = list(current_inputs)
        _ensure_input_dir(current_inputs)
        try:
            inputs, media_kind = expand_inputs(current_inputs)
        except Exception as exc:
            _redraw(config, hardware, state)
            console.print(
                tui.chrome_panel(str(exc), title="Input Problem", border_style=tui.THEME["warn_name"])
            )
            press_to_continue()
            continue

        state.inputs = list(current_inputs)
        state.input_count = len(inputs)
        state.media_kind = media_kind
        return current_inputs


def _prompt_for_task(tasks: list[TaskSpec], interactive: bool) -> str:
    if not interactive:
        raise RuntimeError("Provide --task when running non-interactively.")

    return ask_select(
        title="Available Tasks",
        prompt="Choose task",
        options=[
            SelectOption(task.key, task.label, task.description)
            for task in tasks
        ],
        default_index=0,
    )


def _choose_candidate(
    args_model: str | None,
    args_variant: str | None,
    task: str,
    candidates: list[CandidateModel],
    interactive: bool,
) -> CandidateModel:
    if args_model:
        filtered = [item for item in candidates if item.model_key == args_model]
        if args_variant:
            filtered = [item for item in filtered if item.variant.key == args_variant]
        if not filtered:
            raise RuntimeError(f"Requested model/variant not available: {args_model}/{args_variant or '*'}")
        return filtered[0]

    recommended_key = RECOMMENDED_MODEL_BY_TASK.get(task)
    recommended = next((item for item in candidates if item.model_key == recommended_key), candidates[0])
    if not interactive:
        return recommended

    selected_value = ask_select(
        title="Compatible Models",
        prompt="Choose model",
        options=[
            SelectOption(
                value=str(index),
                label=f"{candidate.label} / {candidate.variant.label}",
                detail=(
                    f"{candidate.variant.estimated_vram_gb:.0f}G VRAM, "
                    f"{candidate.variant.estimated_ram_gb:.0f}G RAM"
                    + (" | recommended" if candidate == recommended else "")
                ),
            )
            for index, candidate in enumerate(candidates)
        ],
        default_index=candidates.index(recommended),
    )
    return candidates[int(selected_value)]


def _prompt_for_prompt(default_prompt: str, interactive: bool) -> str:
    if not interactive:
        return default_prompt

    console = get_console()
    console.print(
        tui.chrome_panel(
            default_prompt,
            title="Recommended Prompt",
            border_style=tui.THEME["primary_name"],
        )
    )
    action = ask_select(
        title="Prompt",
        prompt="Use this prompt?",
        options=[
            SelectOption("keep", "Keep recommended prompt", "Use the template as-is"),
            SelectOption("edit", "Edit prompt", "Open a multiline editor pre-filled with the template"),
        ],
        default_index=0,
    )
    if action == "keep":
        return default_prompt
    custom = ask_prompt_text("Edit prompt", default_body=default_prompt).strip()
    return custom or default_prompt


def _resolve_gpu_selection(
    hardware,
    config,
    candidate,
    raw_gpu_arg: str | None,
    interactive: bool,
    state: tui.SessionState | None = None,
) -> list[int]:
    if not hardware.gpus:
        return []

    recommended_gpus, reasons = recommend_gpu_ids(
        hardware,
        config,
        min_free_vram_gb=candidate.variant.estimated_vram_gb,
        count=candidate.variant.recommended_gpu_count,
    )

    if raw_gpu_arg:
        return _parse_gpu_ids(raw_gpu_arg)

    if not interactive:
        return recommended_gpus

    console = get_console()
    if state is not None:
        _redraw(config, hardware, state)
    for reason in reasons:
        console.print(f"[dim]{reason}[/dim]")

    if not recommended_gpus:
        raise RuntimeError("No free GPU meets the current model requirements.")

    options = [
        SelectOption(str(gpu.index), f"GPU {gpu.index} - {gpu.name}", describe_gpu(gpu, config))
        for gpu in hardware.gpus
    ]
    defaults = [str(item) for item in recommended_gpus]
    picked = ask_checkbox("GPU Selection", options, defaults=defaults)
    if not picked:
        picked = defaults
    return [int(item) for item in picked]


def _parse_gpu_ids(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _ensure_input_dir(raw_inputs: list[str]) -> None:
    if len(raw_inputs) != 1:
        return
    candidate = Path(raw_inputs[0]).expanduser()
    if candidate.exists():
        return
    if candidate.suffix:
        return
    candidate.mkdir(parents=True, exist_ok=True)


def _print_doctor(config, hardware) -> None:
    console = get_console()
    console.print(tui.hardware_card(hardware))
    console.print(tui.config_card(config))
    if hardware.gpus:
        detail_table = Table.grid(padding=(0, 1))
        detail_table.add_column(style=f"bold {tui.THEME['primary_name']}", no_wrap=True)
        detail_table.add_column()
        for gpu in hardware.gpus:
            detail_table.add_row(f"GPU {gpu.index}", describe_gpu(gpu, config))
        console.print(tui.chrome_panel(detail_table, title="GPU Details", border_style=tui.THEME["muted_name"]))


def _print_models(adapters) -> None:
    console = get_console()
    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {tui.THEME['primary_name']}", no_wrap=True)
    table.add_column(style="bold")
    table.add_column(style=tui.THEME["muted_name"])
    table.add_column(style=tui.THEME["muted_name"])
    table.add_row("key", "label", "tasks", "variants")
    table.add_row("", "", "", "")
    for adapter in adapters:
        variants = "; ".join(
            f"{variant.key} ({variant.estimated_vram_gb:.0f}G VRAM)"
            for variant in adapter.spec.variants
        )
        table.add_row(
            adapter.spec.key,
            adapter.spec.label,
            ", ".join(adapter.spec.tasks),
            variants,
        )
    console.print(tui.chrome_panel(table, title="Registered Models", border_style=tui.THEME["primary_name"]))
