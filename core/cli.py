from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from rich.table import Table

from core import tui
from core.cache_inventory import delete_revisions, format_bytes, summarize_models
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
from core.config import load_or_init_config, save_config
from core.console import get_console
from core.hardware import describe_gpu, inspect_hardware, recommend_gpu_ids
from core.locks import reserve_gpus
from core.progress import NullProgress, SuiteProgress
from core.prompts import load_template
from core.registry import build_registry, get_adapter_by_key, list_candidates
from core.runtime import ensure_output_dir, write_manifest
from core.tasks import TASKS, expand_inputs, get_candidate_tasks
from core.types import AppConfig, CandidateModel, HFDownloadSpec, RunRequest, TaskSpec
from models.qwen_image_edit.catalog import QWEN_BUILD_GUIDE
from models.qwen_image_edit.backends import qwen_backend_install_hint, qwen_backend_ready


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


def _auto_scan(current_inputs: list[str], state: tui.SessionState) -> bool:
    """Scan the current inputs into the session state. Returns True if scan found files."""
    _ensure_input_dir(current_inputs)
    try:
        inputs, media_kind = expand_inputs(current_inputs)
    except Exception:
        state.inputs = list(current_inputs)
        state.input_count = 0
        state.media_kind = ""
        return False
    state.inputs = list(current_inputs)
    state.input_count = len(inputs)
    state.media_kind = media_kind
    return state.input_count > 0


def _run_interactive(args, config, hardware, adapters) -> int:
    console = get_console()
    current_inputs: list[str] = list(args.inputs) or ["./input"]

    with console.screen(hide_cursor=False):
        state = tui.SessionState()
        _auto_scan(current_inputs, state)
        while True:
            try:
                hardware = inspect_hardware(config)
                action, current_inputs, config = _main_menu(current_inputs, hardware, adapters, config, state)
                if action == "quit":
                    return 0
                if action != "run":
                    continue
                prepared = _prepare_run(
                    args,
                    config,
                    hardware,
                    adapters,
                    interactive=True,
                    raw_inputs=current_inputs,
                    state=state,
                )
                _ensure_model_downloaded(config, hardware, adapters, prepared, state)
            except BackRequested:
                state = tui.SessionState()
                _auto_scan(current_inputs, state)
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
                    state = tui.SessionState()
                    _auto_scan(current_inputs, state)
                    continue
            else:
                state.status = "complete"
                action = ask_select(
                    title="Run Complete",
                    prompt="What next?",
                    options=[
                        SelectOption("again", "Start another run", "Go back to the main menu"),
                        SelectOption("quit", "Quit", "Exit the suite"),
                    ],
                    default_index=0,
                )
                if action == "quit":
                    return 0
                state = tui.SessionState()
                _auto_scan(current_inputs, state)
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


def _main_menu(current_inputs, hardware, adapters, config, state: tui.SessionState) -> tuple[str, list[str], AppConfig]:
    while True:
        _redraw(config, hardware, state)

        options: list[SelectOption] = []
        inputs_valid = state.input_count > 0
        default_index = 0

        if inputs_valid:
            options.append(
                SelectOption(
                    "run",
                    "Start run",
                    f"Process {state.input_count} {state.media_kind} file(s) from {current_inputs[0] if current_inputs else ''}",
                )
            )
        else:
            options.append(
                SelectOption(
                    "set",
                    "Set input path",
                    f"No files found in {current_inputs[0] if current_inputs else '(none)'}",
                )
            )
            options.append(
                SelectOption("reload", "Rescan current path", "Try reading the current input path again")
            )

        options.append(SelectOption("models", "Manage models", "View downloaded sizes, delete to free disk"))
        options.append(SelectOption("settings", "Settings", "Input path, hardware info, diagnostics"))
        options.append(SelectOption("quit", "Quit", "Exit the suite"))

        action = ask_select(
            title="Main Menu",
            prompt="What now?",
            options=options,
            default_index=default_index,
        )

        if action == "run":
            return "run", current_inputs, config
        if action == "quit":
            return "quit", current_inputs, config
        if action == "models":
            _run_model_manager(config, hardware, adapters, state)
            continue
        if action == "settings":
            current_inputs, config = _settings_menu(current_inputs, hardware, config, state)
            _auto_scan(current_inputs, state)
            continue
        if action == "set":
            current_inputs = _prompt_input_path(current_inputs)
            _auto_scan(current_inputs, state)
            continue
        if action == "reload":
            _auto_scan(current_inputs, state)
            continue


def _settings_menu(current_inputs, hardware, config, state: tui.SessionState) -> tuple[list[str], AppConfig]:
    while True:
        _redraw(config, hardware, state)
        try:
            action = ask_select(
                title="Settings",
                prompt="Choose",
                options=[
                    SelectOption("set", "Set input path", "Choose a different folder or file set"),
                    SelectOption(
                        "trace",
                        f"Live layer tracing: {'on' if config.enable_live_layer_tracing else 'off'}",
                        "Experimental per-layer hook tracing. Significantly slower when enabled.",
                    ),
                    SelectOption(
                        "qwen-builds",
                        "Qwen builds",
                        "Curated smaller HF builds, size hints, and current app support status.",
                    ),
                    SelectOption("hardware", "View hardware", "CPU, GPU, network diagnostics"),
                    SelectOption("back", "Back", "Return to the main menu"),
                ],
                default_index=0,
            )
        except BackRequested:
            return current_inputs, config

        if action == "back":
            return current_inputs, config
        if action == "set":
            current_inputs = _prompt_input_path(current_inputs)
            _auto_scan(current_inputs, state)
            continue
        if action == "trace":
            next_value = not config.enable_live_layer_tracing
            if next_value and not ask_yes_no(
                "Enable true live layer motion tracing? This hooks live module execution and can slow runs noticeably.",
                default=False,
            ):
                continue
            config = replace(config, enable_live_layer_tracing=next_value)
            save_config(config)
            continue
        if action == "qwen-builds":
            _run_qwen_build_guide(config, hardware, state)
            continue
        if action == "hardware":
            _run_hardware_view(config, hardware, state)
            continue


def _run_qwen_build_guide(config, hardware, state) -> None:
    console = get_console()
    _redraw(config, hardware, state)
    console.print(tui.qwen_build_guide_panel(_qwen_build_entries()))
    press_to_continue()


def _qwen_build_entries(task: str | None = None):
    entries = []
    for entry in QWEN_BUILD_GUIDE:
        status = entry.status
        if task == "watermark_remove" and entry.variant_key != "bf16-sequential-offload":
            status = "image_edit only"
        elif qwen_backend_ready(entry.variant_key):
            status = "works in app now"
        else:
            status = qwen_backend_install_hint(entry.variant_key) or entry.status
        entries.append(replace(entry, status=status))
    return tuple(entries)


def _prompt_input_path(current_inputs: list[str]) -> list[str]:
    default = current_inputs[0] if len(current_inputs) == 1 else "./input"
    try:
        raw = ask_path("Folder or file path(s)", default=default).strip()
    except BackRequested:
        return current_inputs
    if not raw:
        return current_inputs
    return shlex.split(raw)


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

    qwen_candidates = [c for c in candidates if c.model_key == "qwen_image_edit"]
    if qwen_candidates and all(c.model_key == "qwen_image_edit" for c in candidates):
        return _choose_qwen_variant(qwen_candidates, task)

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


def _choose_qwen_variant(candidates: list[CandidateModel], task: str) -> CandidateModel:
    """Show the Qwen Build Guide and let the user pick a variant.

    Lists all six entries from `QWEN_BUILD_GUIDE`. Variants that still need an
    optional backend or do not support the current task appear as disabled rows
    so the user can still see the full menu.
    """
    console = get_console()
    build_entries = _qwen_build_entries(task=task)
    console.print(tui.qwen_build_guide_panel(build_entries))

    runnable_by_variant = {candidate.variant.key: candidate for candidate in candidates}

    options: list[SelectOption] = []
    default_index = 0
    for index, entry in enumerate(build_entries):
        disabled_reason: str | None = None
        if entry.variant_key not in runnable_by_variant:
            if task == "watermark_remove" and entry.variant_key != "bf16-sequential-offload":
                disabled_reason = "watermark_remove uses the full 2511 remover LoRA"
            elif not qwen_backend_ready(entry.variant_key):
                disabled_reason = qwen_backend_install_hint(entry.variant_key) or "optional backend not installed"
            else:
                disabled_reason = "not currently runnable on this system"

        label = entry.label
        detail = f"{entry.approx_size}  \u2014  {entry.repo_id}"
        options.append(
            SelectOption(
                value=entry.variant_key,
                label=label,
                detail=detail,
                disabled=disabled_reason,
            )
        )
        if disabled_reason is None and default_index == 0:
            default_index = index

    chosen_variant = ask_select(
        title="Qwen Build",
        prompt="Pick a Qwen build",
        options=options,
        default_index=default_index,
    )
    return runnable_by_variant[chosen_variant]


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


def _run_model_manager(config, hardware, adapters, state) -> None:
    console = get_console()
    while True:
        summaries, claimed, total = summarize_models(adapters, config)
        _redraw(config, hardware, state)
        console.print(tui.models_panel(summaries, claimed, total))
        console.print()

        options: list[SelectOption] = []
        for summary in summaries:
            if summary.is_downloaded:
                detail = f"{format_bytes(summary.downloaded_bytes)} on disk"
                options.append(
                    SelectOption(summary.model_key, f"Delete {summary.label}", detail)
                )
        options.append(SelectOption("refresh", "Refresh", "Rescan the HF cache"))
        options.append(SelectOption("back", "Back", "Return to the main menu"))

        try:
            action = ask_select(
                title="Model Cache",
                prompt="Choose action",
                options=options,
                default_index=len(options) - 1,
            )
        except BackRequested:
            return

        if action == "back":
            return
        if action == "refresh":
            continue

        target = next((s for s in summaries if s.model_key == action), None)
        if target is None:
            continue

        _redraw(config, hardware, state)
        repo_list = "\n".join(f"  - {entry.repo_id} ({format_bytes(entry.size_bytes)})" for entry in target.entries)
        console.print(
            tui.chrome_panel(
                f"About to delete {len(target.entries)} repo(s) for {target.label}:\n\n{repo_list}\n\n"
                f"Frees approximately {format_bytes(target.downloaded_bytes)}.",
                title="Confirm Delete",
                border_style=tui.THEME["danger_name"],
            )
        )
        try:
            confirm = ask_yes_no(f"Delete cached files for {target.label}?", default=False)
        except BackRequested:
            continue
        if not confirm:
            continue
        hashes: list[str] = []
        for entry in target.entries:
            hashes.extend(entry.revision_hashes)
        freed = delete_revisions(hashes, config)
        _redraw(config, hardware, state)
        console.print(
            tui.chrome_panel(
                f"Freed {format_bytes(freed)} from the HF cache.",
                title="Done",
                border_style=tui.THEME["success_name"],
            )
        )
        press_to_continue()


def _ensure_model_downloaded(config, hardware, adapters, prepared, state) -> None:
    """Check that the selected model is downloaded; if not, pre-fetch it with a live view.

    Validates disk space first and offers a smart cleanup flow if short.
    """
    from core.cache_inventory import (
        hf_cache_disk,
        scan_cache,
        summarize_models,
    )

    adapter = get_adapter_by_key(adapters, prepared.candidate.model_key)
    downloads = list(adapter.get_hf_downloads(prepared.candidate.variant, task=prepared.task))
    if not downloads:
        return

    entries, _ = scan_cache(config)
    cached_repo_ids = {
        entry.repo_id for entry in entries if entry.size_bytes >= 10 * 1024 * 1024
    }
    if all(_download_spec_is_ready(spec, config, cached_repo_ids) for spec in downloads):
        return

    summaries, _, _ = summarize_models(adapters, config)

    estimated_bytes = 0
    per_download_size: dict[tuple[str, str, tuple[str, ...]], int] = {}
    for spec in downloads:
        remote = _download_spec_remote_size(spec)
        if remote:
            per_download_size[_download_spec_key(spec)] = remote
            estimated_bytes += remote
    if estimated_bytes == 0:
        estimated_bytes = int(adapter.get_estimated_download_gb(prepared.candidate.variant, task=prepared.task) * (1024 ** 3))

    disk = hf_cache_disk(config)
    if disk is None:
        return  # can't check; let the underlying download error if anything

    safety_bytes = int(estimated_bytes * 1.05) + 512 * 1024 * 1024  # 5% + 512 MiB slack
    if disk.free_bytes < safety_bytes:
        cleaned = _handle_disk_shortage(
            config=config,
            hardware=hardware,
            adapters=adapters,
            state=state,
            label=adapter.spec.label,
            estimated_bytes=safety_bytes,
            summaries=summaries,
        )
        if not cleaned:
            raise BackRequested()

    _run_download_view(
        config=config,
        hardware=hardware,
        state=state,
        adapter=adapter,
        downloads=downloads,
        per_download_size=per_download_size,
        total_bytes=estimated_bytes,
    )


def _handle_disk_shortage(config, hardware, adapters, state, label, estimated_bytes, summaries) -> bool:
    """Show the disk-shortage dialog and loop through cleanup until we have enough space.

    Returns True if there is now enough free space, False if the user cancelled.
    """
    from core.cache_inventory import delete_revisions, format_bytes, hf_cache_disk

    console = get_console()
    while True:
        disk = hf_cache_disk(config)
        if disk is None or disk.free_bytes >= estimated_bytes:
            return True

        _redraw(config, hardware, state)
        console.print(
            tui.disk_shortage_panel(
                label=label,
                estimated_bytes=estimated_bytes,
                free_bytes=disk.free_bytes,
                cache_path=disk.path,
            )
        )

        downloaded_summaries = [s for s in summaries if s.is_downloaded and s.model_key != state.__dict__.get("model_key_running", None)]
        options = [
            SelectOption("cleanup", "Smart cleanup", "Pick cached models to delete"),
            SelectOption("cancel", "Cancel run", "Return to the main menu"),
        ]
        if not downloaded_summaries:
            options = options[1:]  # no cleanup possible
        try:
            action = ask_select(
                title="Free Up Space",
                prompt="Choose",
                options=options,
                default_index=0,
            )
        except BackRequested:
            return False

        if action == "cancel":
            return False
        if action != "cleanup":
            continue

        checkbox_options = [
            SelectOption(
                value=s.model_key,
                label=s.label,
                detail=f"{format_bytes(s.downloaded_bytes)}  \u2022  est {s.estimated_gb:.0f} GiB",
            )
            for s in downloaded_summaries
        ]
        try:
            picks = ask_checkbox(
                "Models to delete",
                checkbox_options,
                defaults=[],
                allow_empty=True,
            )
        except BackRequested:
            continue
        if not picks:
            continue

        hashes: list[str] = []
        for summary in downloaded_summaries:
            if summary.model_key not in picks:
                continue
            for entry in summary.entries:
                hashes.extend(entry.revision_hashes)

        freed = delete_revisions(hashes, config) if hashes else 0
        _redraw(config, hardware, state)
        console.print(
            tui.chrome_panel(
                f"Freed {format_bytes(freed)} from the HF cache.",
                title="Cleanup complete",
                border_style=tui.THEME["success_name"],
            )
        )
        press_to_continue()

        # Refresh summaries and loop to recheck disk space.
        from core.cache_inventory import summarize_models as _summarize

        summaries, _, _ = _summarize(adapters, config)


def _download_spec_key(spec: HFDownloadSpec) -> tuple[str, str, tuple[str, ...]]:
    return spec.repo_type, spec.repo_id, spec.filenames


def _download_spec_label(spec: HFDownloadSpec) -> str:
    if len(spec.filenames) == 1:
        return f"{spec.repo_id} / {spec.filenames[0]}"
    if spec.filenames:
        return f"{spec.repo_id} ({len(spec.filenames)} files)"
    return spec.repo_id


def _download_spec_is_ready(spec: HFDownloadSpec, config, cached_repo_ids: set[str]) -> bool:
    if not spec.filenames:
        return spec.repo_id in cached_repo_ids

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False

    for filename in spec.filenames:
        try:
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=filename,
                repo_type=spec.repo_type,
                cache_dir=str(config.model_cache_dir) if config.model_cache_dir else None,
                local_files_only=True,
            )
        except Exception:
            return False
    return True


def _download_spec_remote_size(spec: HFDownloadSpec) -> int | None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return None

    try:
        info = HfApi().repo_info(spec.repo_id, repo_type=spec.repo_type, files_metadata=True)
    except Exception:
        return None

    siblings = getattr(info, "siblings", []) or []
    if not spec.filenames:
        total = 0
        for sibling in siblings:
            size = getattr(sibling, "size", None)
            if size:
                total += int(size)
        return total or None

    wanted = set(spec.filenames)
    total = 0
    for sibling in siblings:
        sibling_name = getattr(sibling, "rfilename", None) or getattr(sibling, "path", None) or getattr(sibling, "filename", None)
        size = getattr(sibling, "size", None)
        if sibling_name in wanted and size:
            total += int(size)
            wanted.discard(sibling_name)
    if wanted:
        return None
    return total or None


def _run_download_view(config, hardware, state, adapter, downloads, per_download_size, total_bytes) -> None:
    """Pre-fetch each HF repo or selected repo file with a rich.live progress view."""
    import threading
    import time

    from rich.console import Group
    from rich.live import Live
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )
    from rich.text import Text

    from core.cache_inventory import directory_size, repo_cache_path
    from core.network import NetworkSampler

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return  # nothing we can do

    console = get_console()
    _redraw(config, hardware, state)

    progress = Progress(
        SpinnerColumn(style=tui.THEME["primary_name"]),
        TextColumn("[bold " + tui.THEME["primary_name"] + "]{task.description}"),
        BarColumn(complete_style=tui.THEME["primary_name"]),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        expand=True,
    )
    sampler = NetworkSampler()

    header = tui.chrome_panel(
        Text.assemble(
            ("Downloading model: ", tui.THEME["muted_name"]),
            (adapter.spec.label, f"bold {tui.THEME['primary_name']}"),
            (f"   \u2022   {len(downloads)} asset(s)   \u2022   ~{total_bytes / (1024**3):.1f} GiB", tui.THEME["muted_name"]),
        ),
        title="Model Download",
        border_style=tui.THEME["accent_name"],
    )

    error_box: dict[str, Exception | None] = {"error": None}

    def worker(spec: HFDownloadSpec):
        try:
            kwargs = {
                "repo_id": spec.repo_id,
                "repo_type": spec.repo_type,
                "resume_download": True,
                "tqdm_class": None,
            }
            cache_dir = getattr(config, "model_cache_dir", None)
            if cache_dir:
                kwargs["cache_dir"] = str(cache_dir)
            if spec.filenames:
                kwargs["allow_patterns"] = list(spec.filenames)
            snapshot_download(**kwargs)
        except Exception as exc:
            error_box["error"] = exc

    def render():
        return Group(
            header,
            tui.live_hardware_panel(inspect_hardware(config), network=sampler.sample()),
            progress,
        )

    with Live(render(), console=console, refresh_per_second=4, screen=False) as live:
        for spec in downloads:
            error_box["error"] = None
            spec_key = _download_spec_key(spec)
            label = _download_spec_label(spec)
            remote_total = per_download_size.get(spec_key, int(total_bytes / max(len(downloads), 1)))
            cache_path = repo_cache_path(spec.repo_id, repo_type=spec.repo_type, config=config)
            initial = directory_size(cache_path) if cache_path else 0
            task_id = progress.add_task(label, total=remote_total, completed=0)

            thread = threading.Thread(target=worker, args=(spec,), daemon=True)
            thread.start()
            while thread.is_alive():
                if cache_path:
                    current = max(directory_size(cache_path) - initial, 0)
                    progress.update(task_id, completed=min(current, remote_total))
                live.update(render())
                time.sleep(0.3)
            thread.join()
            if error_box["error"] is not None:
                raise RuntimeError(f"Download failed for {label}: {error_box['error']}")
            progress.update(task_id, completed=remote_total)
            live.update(render())


def _run_hardware_view(config, hardware, state) -> None:
    from rich.console import Group
    from rich.live import Live
    from rich.text import Text

    from core.cache_inventory import summarize_models
    from core.completion import wait_for_keypress
    from core.hardware import read_cpu_usage, read_load_average, scan_disk_usage
    from core.network import NetworkSampler, run_speed_test

    console = get_console()
    _redraw(config, hardware, state)
    console.print(
        tui.chrome_panel(
            "Running a one-time 25 MiB Cloudflare speed test, then streaming live stats...\npress any key to return",
            title="Hardware & Diagnostics",
            border_style=tui.THEME["accent_name"],
        )
    )

    try:
        speed_result = run_speed_test()
    except KeyboardInterrupt:
        speed_result = None

    net_sampler = NetworkSampler()
    net_sampler.sample()

    adapters = build_registry()
    _redraw(config, hardware, state)

    hint = Text(
        "press any key to return",
        style=f"italic {tui.THEME['muted_name']}",
    )

    def build_view():
        current_hw = inspect_hardware(config)
        cpu_usage = read_cpu_usage(sample_ms=100)
        load_avg = read_load_average()
        disks = scan_disk_usage(config)
        summaries, _, _ = summarize_models(adapters, config)
        net_sample = net_sampler.sample()
        card = tui.hardware_card(
            current_hw,
            cpu_usage=cpu_usage,
            load_avg=load_avg,
            speed_test=speed_result,
            disks=disks,
            model_summaries=summaries,
            network_sample=net_sample,
        )
        return Group(card, hint)

    try:
        with Live(build_view(), console=console, refresh_per_second=4, screen=False) as live:
            while True:
                if wait_for_keypress(timeout=1.0):
                    break
                live.update(build_view())
    except KeyboardInterrupt:
        pass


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
