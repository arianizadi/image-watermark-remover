from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

from rich.table import Table

from core.console import get_console
from core.tui import THEME, get_questionary_style, glyph, is_interactive_tty, supports_unicode

try:
    import readline
except ImportError:  # pragma: no cover
    readline = None


Completer = Callable[[str, int], str | None]


class BackRequested(Exception):
    """Raised when the user hits Esc / Ctrl-C inside a prompt to pop back a menu."""


@dataclass(frozen=True)
class SelectOption:
    value: str
    label: str
    detail: str = ""
    disabled: str | None = None


def _questionary():
    try:
        import questionary

        return questionary
    except ImportError:
        return None


def _flush_console() -> None:
    console = get_console()
    try:
        console.file.flush()
    except Exception:
        pass


def _qmark() -> str:
    return glyph("\u203a", "?")


def _back_on_none(value):
    if value is None:
        raise BackRequested()
    return value


def _safe_ask(question):
    """Run a questionary Question and translate Esc/Ctrl-C into BackRequested."""
    try:
        answer = question.ask()
    except KeyboardInterrupt:
        raise BackRequested()
    return _back_on_none(answer)


def _bind_escape(question):
    """Attach an Esc key binding so Esc cancels the prompt like Ctrl-C."""
    try:
        app = getattr(question, "application", None)
        if app is None:
            return
        kb = app.key_bindings
        if kb is None:
            return
        from prompt_toolkit.keys import Keys

        @kb.add(Keys.Escape, eager=True)
        def _(event):
            event.app.exit(result=None)
    except Exception:
        pass


def ask_text(prompt: str, default: str | None = None) -> str:
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        question = q.text(
            prompt,
            default=default or "",
            qmark=_qmark(),
            style=get_questionary_style(),
        )
        _bind_escape(question)
        answer = _safe_ask(question)
        return answer.strip() or (default or "")

    console = get_console()
    suffix = f" [{default}]" if default not in (None, "") else ""
    raw = console.input(f"{prompt}{suffix}: ").strip()
    if raw:
        return raw
    return default or ""


def ask_prompt_text(prompt: str, default_body: str) -> str:
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        question = q.text(
            prompt,
            default=default_body or "",
            multiline=True,
            qmark=_qmark(),
            style=get_questionary_style(),
            instruction="(edit freely, esc+enter to submit)",
        )
        answer = _safe_ask(question)
        return answer.strip() or default_body

    return ask_text(prompt, default=default_body) or default_body


def ask_choice(prompt: str, choices: list[str], default: str | None = None) -> str:
    default_choice = default or choices[0]
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        question = q.select(
            prompt,
            choices=choices,
            default=default_choice,
            qmark=_qmark(),
            style=get_questionary_style(),
        )
        _bind_escape(question)
        return _safe_ask(question)

    choice_set = {choice.lower(): choice for choice in choices}
    console = get_console()
    while True:
        suffix = f" [{' / '.join(choices)} | default: {default_choice}]"
        with _completion_context(_choice_completer(choices)):
            raw = console.input(f"{prompt}{suffix}: ").strip()
        value = raw or default_choice
        normalized = value.lower()
        if normalized in choice_set:
            return choice_set[normalized]
        console.print(f"[yellow]Choose one of: {', '.join(choices)}[/yellow]")


def ask_select(
    title: str,
    prompt: str,
    options: list[SelectOption] | list[str],
    default_index: int = 0,
) -> str:
    normalized = _normalize_options(options)
    if not normalized:
        raise ValueError("ask_select requires at least one option")

    if default_index < 0 or default_index >= len(normalized):
        default_index = 0

    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()

        choices = []
        for opt in normalized:
            label = opt.label
            if opt.detail:
                label = f"{opt.label}  \u2014  {opt.detail}" if supports_unicode() else f"{opt.label}  -  {opt.detail}"
            choices.append(q.Choice(title=label, value=opt.value, disabled=opt.disabled))

        # Make sure the default index points at a runnable (non-disabled) entry.
        picker_default = choices[default_index].value
        if normalized[default_index].disabled:
            for idx, opt in enumerate(normalized):
                if not opt.disabled:
                    picker_default = choices[idx].value
                    break

        question = q.select(
            prompt,
            choices=choices,
            default=picker_default,
            qmark=_qmark(),
            style=get_questionary_style(),
            instruction="(\u2191\u2193 navigate, enter select, esc back)"
            if supports_unicode()
            else "(arrows, enter, esc back)",
            use_shortcuts=False,
        )
        _bind_escape(question)
        return _safe_ask(question)

    return _legacy_ask_select(title, prompt, normalized, default_index)


def ask_checkbox(
    title: str,
    options: list[SelectOption],
    defaults: Sequence[str] | None = None,
    allow_empty: bool = False,
) -> list[str]:
    normalized = _normalize_options(options)
    if not normalized:
        return []

    default_values = set(defaults or [])
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        q.print(f"\n{title}", style=f"bold fg:{THEME['primary']}")

        choices = []
        for opt in normalized:
            label = opt.label
            if opt.detail:
                label = f"{opt.label}  \u2014  {opt.detail}" if supports_unicode() else f"{opt.label}  -  {opt.detail}"
            choices.append(
                q.Choice(title=label, value=opt.value, checked=opt.value in default_values)
            )

        def _validate(items):
            if not items and not allow_empty:
                return "pick at least one"
            return True

        question = q.checkbox(
            "Select (space to toggle, enter to confirm)",
            choices=choices,
            qmark=_qmark(),
            style=get_questionary_style(),
            validate=_validate,
            instruction="(space toggle, enter confirm, esc back)",
        )
        _bind_escape(question)
        return _safe_ask(question)

    console = get_console()
    console.print(f"\n[bold]{title}[/]")
    for opt in normalized:
        marker = "*" if opt.value in default_values else " "
        console.print(f"  [{marker}] {opt.label}  {opt.detail}")
    raw = ask_text(
        "Enter comma-separated values",
        default=",".join(default_values) if default_values else None,
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


def ask_path(prompt: str, default: str | None = None, directories_only: bool = False) -> str:
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        question = q.path(
            prompt,
            default=default or "",
            only_directories=directories_only,
            qmark=_qmark(),
            style=get_questionary_style(),
        )
        _bind_escape(question)
        answer = _safe_ask(question)
        return answer.strip() or (default or "")

    console = get_console()
    suffix = f" [{default}]" if default not in (None, "") else ""
    with _completion_context(_path_completer(directories_only=directories_only)):
        raw = console.input(f"{prompt}{suffix}: ").strip()
    if raw:
        return raw
    return default or ""


def wait_for_keypress(timeout: float = 0.5) -> bool:
    """Non-blocking wait for any keypress. Returns True if a key was pressed."""
    if not sys.stdin.isatty():
        return False
    try:
        import select
        import termios
        import tty
    except ImportError:
        return False

    fd = sys.stdin.fileno()
    try:
        old = termios.tcgetattr(fd)
    except termios.error:
        return False
    try:
        tty.setcbreak(fd)
        ready, _, _ = select.select([fd], [], [], timeout)
        if ready:
            try:
                os.read(fd, 16)
            except OSError:
                pass
            return True
        return False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def press_to_continue(message: str = "press enter to continue") -> None:
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        try:
            q.press_any_key_to_continue(message, style=get_questionary_style()).ask()
            return
        except Exception:
            pass
    console = get_console()
    try:
        console.input(f"[dim]{message}[/dim] ")
    except EOFError:
        return


def ask_yes_no(prompt: str, default: bool = False) -> bool:
    q = _questionary()
    if q is not None and is_interactive_tty():
        _flush_console()
        question = q.confirm(
            prompt,
            default=default,
            qmark=_qmark(),
            style=get_questionary_style(),
        )
        _bind_escape(question)
        return bool(_safe_ask(question))

    default_text = "y" if default else "n"
    choice = ask_choice(prompt, ["y", "n"], default=default_text)
    return choice == "y"


def path_suggestions(prefix: str, directories_only: bool = False) -> list[str]:
    raw_dir, raw_partial = _split_prefix(prefix)
    expanded_dir = Path(raw_dir).expanduser() if raw_dir else Path(".")
    if not expanded_dir.exists() or not expanded_dir.is_dir():
        return []

    suggestions: list[str] = []
    for entry in sorted(expanded_dir.iterdir(), key=lambda item: item.name.lower()):
        if not entry.name.startswith(raw_partial):
            continue
        if directories_only and not entry.is_dir():
            continue
        rendered = f"{raw_dir}{entry.name}" if raw_dir else entry.name
        if entry.is_dir():
            rendered += "/"
        suggestions.append(rendered)
    return suggestions


def choice_suggestions(prefix: str, choices: list[str]) -> list[str]:
    lowered = prefix.lower()
    return [choice for choice in choices if choice.lower().startswith(lowered)]


def _legacy_ask_select(
    title: str,
    prompt: str,
    normalized: list[SelectOption],
    default_index: int,
) -> str:
    console = get_console()
    while True:
        table = Table(title=title)
        table.add_column("#", style="cyan", no_wrap=True)
        table.add_column("Option", style="bold")
        table.add_column("Details")
        for index, option in enumerate(normalized, start=1):
            parts = [option.detail] if option.detail else []
            if index - 1 == default_index and not option.disabled:
                parts.append("default")
            if option.disabled:
                parts.append(f"unavailable: {option.disabled}")
            detail = " | ".join(parts)
            row_style = "dim" if option.disabled else ""
            table.add_row(str(index), option.label, detail, style=row_style or None)
        console.print(table)
        raw = ask_text(prompt, default=str(default_index + 1)).strip()
        if raw.isdigit():
            selection = int(raw)
            if 1 <= selection <= len(normalized):
                chosen = normalized[selection - 1]
                if chosen.disabled:
                    console.print(f"[yellow]That option is unavailable: {chosen.disabled}[/yellow]")
                    continue
                return chosen.value
        console.print(f"[yellow]Choose a number from 1 to {len(normalized)}.[/yellow]")


def _normalize_options(options: list[SelectOption] | list[str]) -> list[SelectOption]:
    normalized: list[SelectOption] = []
    for option in options:
        if isinstance(option, SelectOption):
            normalized.append(option)
        else:
            normalized.append(SelectOption(value=option, label=option))
    return normalized


def _choice_completer(choices: list[str]) -> Completer:
    def complete(text: str, state: int) -> str | None:
        suggestions = choice_suggestions(text, choices)
        return suggestions[state] if state < len(suggestions) else None

    return complete


def _path_completer(directories_only: bool = False) -> Completer:
    def complete(text: str, state: int) -> str | None:
        suggestions = path_suggestions(text, directories_only=directories_only)
        return suggestions[state] if state < len(suggestions) else None

    return complete


def _split_prefix(prefix: str) -> tuple[str, str]:
    if prefix.endswith("/"):
        return prefix, ""
    raw_dir, raw_partial = os.path.split(prefix)
    if raw_dir:
        raw_dir = raw_dir + "/"
    return raw_dir, raw_partial


@contextmanager
def _completion_context(completer: Completer) -> Iterator[None]:
    if readline is None or not sys.stdin.isatty():
        yield
        return

    old_completer = readline.get_completer()
    old_delims = readline.get_completer_delims()
    try:
        readline.parse_and_bind("tab: complete")
        readline.set_completer(completer)
        readline.set_completer_delims(" \t\n")
        yield
    finally:
        readline.set_completer(old_completer)
        readline.set_completer_delims(old_delims)
