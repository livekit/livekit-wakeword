"""The CLI's terminal UI: a column of steps drawn with rich, and menus with questionary.

    ┌  livekit-wakeword setup
    │
    ◇  Wake word  hey livekit · en
    │
    ◆  How do they sound?
    │  › Good, generate 1,650 clips
    └  ✔ Datasets ready

Menus only appear when a person is at the terminal (`interactive`); otherwise every call that
would ask returns its default, so scripts, CI and notebooks never block.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar

from rich.console import Console
from rich.markup import escape

if TYPE_CHECKING:
    import questionary

T = TypeVar("T")
BAR = "[dim]│[/]"


class UI:
    def __init__(self, console: Console | None = None, interactive: bool | None = None) -> None:
        self.console = console or Console(highlight=False)
        if interactive is None:
            interactive = self.console.is_terminal and sys.stdin.isatty()
        self.interactive = interactive
        self.verbose = False  # tracebacks of unexpected errors

    def _print(self, text: str = "") -> None:
        self.console.print(text, soft_wrap=True)  # links and the gutter stay whole

    @contextmanager
    def session(self, title: str) -> Iterator[None]:
        """A command: its title, then Ctrl+C anywhere (a menu, a bar) stops it with exit 130, and an
        unexpected error ends it with one ✖ line and exit 1 (the traceback with --verbose)."""
        self._print(f"[dim]┌[/]  [bold]{escape(title)}[/]")
        self._print(BAR)
        try:
            yield
        except KeyboardInterrupt:
            self._print()
            self.fail("Stopped")
            raise SystemExit(130) from None
        except Exception as e:
            import click
            import typer

            if isinstance(
                e, (typer.Exit, click.exceptions.Exit, click.ClickException, click.Abort)
            ):
                raise  # typer's own exits and usage errors
            if self.verbose:
                self.console.print_exception()
            self.fail(f"Unexpected error: {type(e).__name__}: {e}")
            if not self.verbose:
                self._print("   Run again with -v for the details, and please report it.")
            raise SystemExit(1) from None

    def step(self, title: str, *lines: str, mark: str = "[green]◇[/]") -> None:
        """A finished step: its title and indented lines (rich markup)."""
        self._print(f"{mark}  {title}")
        for line in lines:
            self._print(f"{BAR}    {line}")
        self._print(BAR)

    def note(self, text: str) -> None:
        """A detail line (--verbose logs)."""
        self._print(f"{BAR}  [dim]{escape(text)}[/]")

    def warn(self, text: str) -> None:
        self.step(f"[yellow]{escape(text[:1].upper() + text[1:])}[/]", mark="[yellow]▲[/]")

    def done(self, text: str, *lines: str) -> None:
        self._print(f"[dim]└[/]  [green]✔[/] {text}")
        for line in lines:
            self._print(f"   {line}")

    def fail(self, text: str) -> None:
        self._print(f"[dim]└[/]  [red]■ {escape(text)}[/]")

    def select(self, question: str, choices: Sequence[tuple[str, T]], default: T) -> T:
        """A choice from `choices` (label, value); `default` when nobody can answer. Ctrl+C
        raises KeyboardInterrupt."""
        if not self.interactive:
            return default
        import questionary

        options = [questionary.Choice(label, value=value) for label, value in choices]
        picked = next((o for o in options if o.value == default), None)
        answer: T = questionary.select(
            question,
            options,
            default=picked,
            qmark="◆ ",
            pointer="›",
            instruction=" ",
            style=_style(),
        ).unsafe_ask()  # Ctrl+C raises instead of answering None
        self._print(BAR)
        return answer

    def ask(
        self, question: str, default: str = "", validate: Callable[[str], str | None] | None = None
    ) -> str | None:
        """A line of text; `validate` returns an error message or None. None when nobody can
        answer; Ctrl+C raises KeyboardInterrupt."""
        if not self.interactive:
            return None
        import questionary

        def check(text: str) -> bool | str:
            return True if validate is None else (validate(text) or True)

        answer: str = questionary.text(
            question, default=default, qmark="◆ ", validate=check, style=_style()
        ).unsafe_ask()
        self._print(BAR)
        return answer

    @contextmanager
    def status(self, text: str) -> Iterator[None]:
        """A spinner while something without a count runs."""
        if not self.console.is_terminal:
            self._print(f"{BAR}  {escape(text)}…")
            yield
            return
        with self.console.status(f" {escape(text)}", spinner="dots"):
            yield

    @contextmanager
    def progress(
        self, label: Callable[[str], str] = str
    ) -> Iterator[Callable[[str, int, int], None]]:
        """A callback `(stage, done, total)` (`label(stage)` names the stage; total 0: no count
        yet): one loading line with a spinner, and a ✔ line as each stage finishes. Without a
        terminal: a line per stage and every quarter."""
        if not self.console.is_terminal:
            last: dict[str, int] = {}

            def log(stage: str, done: int, total: int) -> None:
                quarter = 4 * done // total if total else 0
                if last.get(stage, -1) < quarter:
                    last[stage] = quarter
                    count = f"  {done:,}/{total:,}" if total else ""
                    self._print(f"{BAR}  {escape(label(stage))}{count}")

            yield log
            return
        now: dict[str, Any] = {"stage": None}

        def finish() -> None:
            if now["stage"] is not None:
                took = _duration(time.monotonic() - now["start"])
                count = f" · {now['total']:,}" if now["total"] else ""
                self._print(f"{BAR}  [green]✔[/] {escape(label(now['stage']))}{count} · {took}")

        ready = " Getting ready"
        with self.console.status(ready, spinner="dots") as status:

            def update(stage: str, done: int, total: int) -> None:
                if stage != now["stage"]:  # stages run one after another
                    finish()
                    now.update(stage=stage, start=time.monotonic())
                now["total"] = total
                count = f"  {done:,}/{total:,}  {100 * done // total}%" if total else ""
                if total and 0 < done < total:  # from the pace so far
                    left = (time.monotonic() - now["start"]) * (total - done) / done
                    count += f"  · about {_duration(left)} left"
                status.update(f" {escape(label(stage))}[dim]{count}[/]")

            yield update
        finish()
        self._print(BAR)


def _duration(seconds: float) -> str:
    """ "42 s", "3 min 05 s"."""
    s = round(seconds)
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"


def _style() -> questionary.Style:
    import questionary

    return questionary.Style(
        [
            ("qmark", "fg:ansicyan bold"),
            ("question", "bold"),
            ("pointer", "fg:ansicyan bold"),
            ("highlighted", "fg:ansicyan"),
            ("answer", "fg:ansigreen"),
        ]
    )
