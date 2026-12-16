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
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, TypeVar

from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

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

    def _print(self, text: str = "") -> None:
        self.console.print(text, soft_wrap=True)  # links and the gutter stay whole

    @contextmanager
    def session(self, title: str) -> Iterator[None]:
        """A command: its title, then Ctrl+C anywhere (a menu, a bar) stops it with exit 130."""
        self._print(f"[dim]┌[/]  [bold]{escape(title)}[/]")
        self._print(BAR)
        try:
            yield
        except KeyboardInterrupt:
            self._print()
            self.fail("Stopped")
            raise SystemExit(130) from None

    def step(self, title: str, *lines: str, mark: str = "[green]◇[/]") -> None:
        """A finished step: its title and indented lines (rich markup)."""
        self._print(f"{mark}  {title}")
        for line in lines:
            self._print(f"{BAR}    {line}")
        self._print(BAR)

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
        """A callback `(stage, done, total)` that draws one bar per stage (`label(stage)` names
        it; total 0 is a spinner). Without a terminal: a line per stage and every quarter."""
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
        bars = Progress(
            TextColumn(BAR),
            SpinnerColumn(finished_text="[green]✔[/]"),
            TextColumn("{task.description}"),
            BarColumn(bar_width=28),
            _Count(),
            TimeRemainingColumn(compact=True, elapsed_when_finished=True),
            console=self.console,
        )
        tasks: dict[str, TaskID] = {}

        def update(stage: str, done: int, total: int) -> None:
            if stage not in tasks:
                for other in tasks.values():  # stages run one after another
                    t = bars.tasks[other]
                    bars.update(other, total=t.total or 1, completed=t.total or 1)
                tasks[stage] = bars.add_task(escape(label(stage)), total=None)
            bars.update(tasks[stage], total=total or None, completed=done)

        with bars:
            yield update
            for t in bars.tasks:
                bars.update(t.id, total=t.total or 1, completed=t.total or 1)
        self._print(BAR)


class _Count(ProgressColumn):
    """ "1,150/1,650", or nothing while the stage has no count."""

    def render(self, task: Task) -> Text:
        if not task.total:
            return Text("")
        return Text(f"{int(task.completed):,}/{int(task.total):,}", style="progress.download")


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
