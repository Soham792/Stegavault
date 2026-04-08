"""
stegavault.tui.app
------------------
StegaVault Terminal UI — built with Textual.

Layout (3-panel):
  ┌─────────────────┬──────────────────────────┬──────────────────┐
  │  LEFT SIDEBAR   │     CENTRE MAIN PANE      │   RIGHT LOG      │
  │  File Browser   │  Active operation +       │  Output &        │
  │  Method Tree    │  Live metrics / results   │  history         │
  └─────────────────┴──────────────────────────┴──────────────────┘

Key bindings:
  e       → Embed wizard
  x       → Extract wizard
  a       → Analyse file
  c       → Capacity check
  m       → Browse methods
  q / ESC → Quit
  ?       → Help
  j/k     → Navigate lists
  /       → Filter
  Tab     → Move between panels
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, ScrollableContainer, Vertical
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Markdown,
    ProgressBar,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from stegavault.core.engine import StegaCore
from stegavault.core.models import EmbedMethod, SecurityLevel
from stegavault.methods.registry import list_methods
from stegavault.analysis import StegAnalyser

# ---------------------------------------------------------------------------
# Colour / style constants
# ---------------------------------------------------------------------------

_BANNER = """\
 ╔═══════════════════════════════════════════╗
 ║   StegaVault  —  Research Steganography  ║
 ║   Embed · Detect · Analyse               ║
 ╚═══════════════════════════════════════════╝"""

_HELP_TEXT = """
# StegaVault TUI — Keyboard Reference

| Key      | Action                          |
|----------|---------------------------------|
| **e**    | Open Embed wizard               |
| **x**    | Open Extract wizard             |
| **a**    | Analyse selected file           |
| **c**    | Capacity estimate               |
| **m**    | Browse registered methods       |
| **Tab**  | Move focus between panels       |
| **j/k**  | Navigate up/down in lists       |
| **/**    | Filter file browser             |
| **?**    | Toggle this help screen         |
| **q**    | Quit StegaVault                 |

## Workflow

1. Select a carrier image in the **left panel** file browser.
2. Press **e** to open the Embed wizard, enter payload path and password.
3. Press **a** on a suspected stego image to run all steganalysis detectors.
4. The **right panel** shows a live log of all operations.

## Security levels

| Level   | Capacity  | Detectability |
|---------|-----------|---------------|
| low     | Maximum   | Detectable by SRM |
| medium  | Balanced  | Resistant to basic analysis |
| high    | Minimum   | State-of-the-art resistance |
"""


# ---------------------------------------------------------------------------
# Modal screens
# ---------------------------------------------------------------------------

class HelpScreen(ModalScreen):
    """Full-screen help overlay."""

    BINDINGS = [Binding("escape,q,?", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        yield Container(
            Markdown(_HELP_TEXT),
            Button("Close  [ESC]", id="close_help", variant="primary"),
            id="help_container",
        )

    @on(Button.Pressed, "#close_help")
    def close(self) -> None:
        self.dismiss()


class EmbedWizard(ModalScreen):
    """Embed wizard: collect carrier, payload, method, password, security level."""

    BINDINGS = [Binding("escape", "dismiss", "Cancel")]

    def __init__(self, carrier_path: Path | None = None) -> None:
        super().__init__()
        self._carrier = str(carrier_path) if carrier_path else ""

    def compose(self) -> ComposeResult:
        yield Container(
            Label("═══  Embed Wizard  ═══", id="wiz_title"),
            Label("Carrier image path:"),
            Input(value=self._carrier, placeholder="path/to/cover.png", id="carrier_input"),
            Label("Payload file path:"),
            Input(placeholder="path/to/secret.pdf", id="payload_input"),
            Label("Output path (blank = auto):"),
            Input(placeholder="output_stego.png", id="output_input"),
            Label("Method:"),
            Input(value="adaptive_lsb", placeholder="adaptive_lsb", id="method_input"),
            Label("Security level (low/medium/high):"),
            Input(value="medium", id="level_input"),
            Label("Password (leave blank for none):"),
            Input(password=True, placeholder="••••••••", id="pw_input"),
            Horizontal(
                Button("Embed", variant="success", id="do_embed"),
                Button("Cancel", variant="error", id="cancel_embed"),
                id="wiz_buttons",
            ),
            id="embed_wizard",
        )

    @on(Button.Pressed, "#cancel_embed")
    def cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#do_embed")
    def submit(self) -> None:
        self.dismiss({
            "carrier":  self.query_one("#carrier_input", Input).value,
            "payload":  self.query_one("#payload_input", Input).value,
            "output":   self.query_one("#output_input", Input).value,
            "method":   self.query_one("#method_input", Input).value,
            "level":    self.query_one("#level_input", Input).value,
            "password": self.query_one("#pw_input", Input).value,
        })


class ExtractWizard(ModalScreen):
    """Extract wizard."""

    BINDINGS = [Binding("escape", "dismiss", "Cancel")]

    def __init__(self, stego_path: Path | None = None) -> None:
        super().__init__()
        self._stego = str(stego_path) if stego_path else ""

    def compose(self) -> ComposeResult:
        yield Container(
            Label("═══  Extract Wizard  ═══", id="wiz_title"),
            Label("Stego image path:"),
            Input(value=self._stego, placeholder="path/to/stego.png", id="stego_input"),
            Label("Output path for recovered payload:"),
            Input(placeholder="recovered_payload.bin", id="out_input"),
            Label("Method used during embedding:"),
            Input(value="adaptive_lsb", id="method_input"),
            Label("Security level:"),
            Input(value="medium", id="level_input"),
            Label("Password:"),
            Input(password=True, placeholder="••••••••", id="pw_input"),
            Horizontal(
                Button("Extract", variant="success", id="do_extract"),
                Button("Cancel",  variant="error",   id="cancel_extract"),
                id="wiz_buttons",
            ),
            id="extract_wizard",
        )

    @on(Button.Pressed, "#cancel_extract")
    def cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#do_extract")
    def submit(self) -> None:
        self.dismiss({
            "stego":    self.query_one("#stego_input",  Input).value,
            "output":   self.query_one("#out_input",    Input).value,
            "method":   self.query_one("#method_input", Input).value,
            "level":    self.query_one("#level_input",  Input).value,
            "password": self.query_one("#pw_input",     Input).value,
        })


# ---------------------------------------------------------------------------
# Metrics panel widget
# ---------------------------------------------------------------------------

class MetricsPanel(Static):
    """Displays live operation metrics in the centre pane."""

    DEFAULT_CSS = """
    MetricsPanel {
        border: solid $accent;
        padding: 1 2;
        height: auto;
        min-height: 8;
    }
    """

    def update_embed_result(self, result: Any) -> None:
        self.update(
            f"[bold green]✓ Embed complete[/]\n\n"
            f"Method:    [cyan]{result.method.value}[/]\n"
            f"PSNR:      [yellow]{result.psnr_db:.2f} dB[/]\n"
            f"SSIM:      [yellow]{result.ssim:.6f}[/]\n"
            f"Payload:   [magenta]{result.payload_bits:,} bits[/]\n"
            f"Encrypted: [green]{'Yes' if result.metadata.get('encrypted') else 'No'}[/]"
        )

    def update_analysis(self, bundle: Any) -> None:
        colour = {"CLEAN": "green", "SUSPICIOUS": "yellow", "STEGO_DETECTED": "red"}
        v = bundle.overall_verdict
        c = colour.get(v, "white")
        lines = [f"[bold {c}]Verdict: {v}[/]  Confidence: {bundle.overall_confidence:.1%}\n"]
        for r in bundle.results:
            icon = "✓" if r.triggered else "·"
            col  = "red" if r.triggered else "dim"
            lines.append(f"[{col}]{icon} {r.detector:25s} {r.metric_value:.4f}[/]")
        if bundle.estimated_payload_bytes:
            lines.append(f"\n[yellow]Estimated hidden payload: ~{bundle.estimated_payload_bytes:,} bytes[/]")
        self.update("\n".join(lines))

    def update_capacity(self, report: Any) -> None:
        self.update(
            f"[bold]Capacity Report[/]\n\n"
            f"Method:     [cyan]{report.method.value}[/]\n"
            f"Safe bytes: [green]{report.safe_bytes:,}[/]\n"
            f"Max bits:   [yellow]{report.max_bits:,}[/]\n"
            f"PSNR est.:  [yellow]{report.psnr_estimate_db:.1f} dB[/]\n"
            f"SSIM est.:  [yellow]{report.ssim_estimate:.4f}[/]\n"
            + ("\n".join(f"[dim]⚠  {n}[/]" for n in report.notes) if report.notes else "")
        )

    def show_progress(self, stage: str, fraction: float) -> None:
        bar_len = 30
        filled  = int(bar_len * fraction)
        bar     = "█" * filled + "░" * (bar_len - filled)
        self.update(f"{stage}\n\n[cyan]{bar}[/] {fraction:.0%}")


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

class StegaVaultApp(App):
    """StegaVault Terminal UI."""

    CSS = """
    /* ── Global ── */
    Screen { background: $surface; }

    /* ── Header / Footer ── */
    Header { background: $accent-darken-2; color: $text; }

    /* ── Three-panel layout ── */
    #main_layout {
        layout: horizontal;
        height: 1fr;
    }

    #left_panel {
        width: 28;
        min-width: 22;
        border-right: solid $accent-darken-2;
    }

    #centre_panel {
        width: 1fr;
        border-right: solid $accent-darken-2;
    }

    #right_panel { width: 36; min-width: 24; }

    /* ── Left sidebar ── */
    #left_panel Label { padding: 0 1; color: $accent; }
    DirectoryTree { height: 1fr; }
    #method_list  { height: 12; border-top: solid $accent-darken-2; }

    /* ── Centre pane ── */
    #banner {
        padding: 0 2;
        color: $accent;
        text-style: bold;
        height: 6;
    }

    #metrics { margin: 0 1; }

    #progress_bar { margin: 1 2; }

    /* ── Right log ── */
    #right_panel Label { padding: 0 1; color: $accent; }
    RichLog { height: 1fr; }

    /* ── Modals ── */
    #embed_wizard, #extract_wizard, #help_container {
        background: $surface;
        border: double $accent;
        padding: 2 4;
        width: 70;
        height: auto;
        margin: 4 8;
    }
    #wiz_title    { text-style: bold; color: $accent; padding-bottom: 1; }
    #wiz_buttons  { margin-top: 1; height: auto; }
    #wiz_buttons Button { margin-right: 2; }
    Input         { margin-bottom: 1; }
    """

    TITLE   = "StegaVault"
    SUBTITLE = "Research-Grade Steganography Toolkit"
    BINDINGS = [
        Binding("e",      "embed",    "Embed"),
        Binding("x",      "extract",  "Extract"),
        Binding("a",      "analyse",  "Analyse"),
        Binding("c",      "capacity", "Capacity"),
        Binding("m",      "methods",  "Methods"),
        Binding("question_mark", "help",  "Help"),
        Binding("q",      "quit",     "Quit"),
    ]

    # Reactive state
    selected_file: reactive[Path | None] = reactive(None)
    status_text:   reactive[str]         = reactive("Ready.")

    def __init__(self) -> None:
        super().__init__()
        self._engine   = StegaCore(progress_callback=self._on_progress)
        self._analyser = StegAnalyser()

    # ------------------------------------------------------------------
    # Compose
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Horizontal(id="main_layout"):
            # ── LEFT ──
            with Vertical(id="left_panel"):
                yield Label("📁 File Browser")
                yield DirectoryTree(".", id="file_tree")
                yield Label("⚙  Methods")
                yield ListView(
                    *[ListItem(Label(m["id"]), id=f"method_{m['id']}")
                      for m in list_methods()],
                    id="method_list",
                )

            # ── CENTRE ──
            with ScrollableContainer(id="centre_panel"):
                yield Static(_BANNER, id="banner")
                yield MetricsPanel("Select a file and press [e]mbed, e[x]tract, or [a]nalyse.", id="metrics")
                yield ProgressBar(total=100, show_eta=False, id="progress_bar")
                with TabbedContent(id="tabs"):
                    with TabPane("Results", id="tab_results"):
                        yield Static("", id="results_area")
                    with TabPane("Methods", id="tab_methods"):
                        yield DataTable(id="methods_table")
                    with TabPane("Log", id="tab_log"):
                        yield RichLog(id="centre_log", markup=True)

            # ── RIGHT ──
            with Vertical(id="right_panel"):
                yield Label("📋 Operation Log")
                yield RichLog(id="op_log", markup=True, highlight=True)

        yield Footer()

    # ------------------------------------------------------------------
    # On mount
    # ------------------------------------------------------------------

    def on_mount(self) -> None:
        self._populate_methods_table()
        log = self.query_one("#op_log", RichLog)
        log.write("[bold cyan]StegaVault TUI started.[/]")
        log.write("Select a file in the left panel.")
        log.write("Press [bold]?[/] for help, [bold]q[/] to quit.")
        # Hide progress bar initially
        self.query_one("#progress_bar", ProgressBar).update(progress=0)

    def _populate_methods_table(self) -> None:
        table = self.query_one("#methods_table", DataTable)
        table.add_columns("ID", "Display Name", "Carriers")
        for m in list_methods():
            table.add_row(m["id"], m["name"], m["carriers"])

    # ------------------------------------------------------------------
    # File selection
    # ------------------------------------------------------------------

    @on(DirectoryTree.FileSelected)
    def file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self.selected_file = event.path
        self.status_text = f"Selected: {event.path.name}"
        log = self.query_one("#op_log", RichLog)
        log.write(f"[green]→ {event.path}[/]")

    # ------------------------------------------------------------------
    # Key actions
    # ------------------------------------------------------------------

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_embed(self) -> None:
        self.push_screen(EmbedWizard(self.selected_file), self._handle_embed)

    def action_extract(self) -> None:
        self.push_screen(ExtractWizard(self.selected_file), self._handle_extract)

    def action_analyse(self) -> None:
        if not self.selected_file:
            self._log("⚠  No file selected. Click a file in the left panel first.")
            return
        self._run_analysis(self.selected_file)

    def action_capacity(self) -> None:
        if not self.selected_file:
            self._log("⚠  No file selected.")
            return
        self._run_capacity(self.selected_file)

    def action_methods(self) -> None:
        self.query_one("#tabs").active = "tab_methods"

    # ------------------------------------------------------------------
    # Embed handler
    # ------------------------------------------------------------------

    def _handle_embed(self, result: dict | None) -> None:
        if not result:
            return
        carrier = result["carrier"]
        payload = result["payload"]
        if not carrier or not payload:
            self._log("[red]✗ Carrier and payload paths are required.[/]")
            return
        self._do_embed(result)

    @work(thread=True)
    def _do_embed(self, params: dict) -> None:
        _LEVELS = {"low": SecurityLevel.LOW, "medium": SecurityLevel.MEDIUM,
                   "high": SecurityLevel.HIGH}
        try:
            carrier_bytes = Path(params["carrier"]).read_bytes()
            payload_bytes = Path(params["payload"]).read_bytes()
            output_path   = Path(params["output"]) if params["output"] else None
            level         = _LEVELS.get(params["level"].lower(), SecurityLevel.MEDIUM)

            self._log(f"[cyan]Embedding {len(payload_bytes):,} bytes into {Path(params['carrier']).name}…[/]")

            result = self._engine.embed(
                carrier_bytes, payload_bytes,
                method=params["method"],
                password=params["password"],
                output_path=output_path,
                security_level=level,
            )

            self.call_from_thread(
                self.query_one("#metrics", MetricsPanel).update_embed_result, result
            )
            self.call_from_thread(self.query_one("#tabs").query_one("#tab_results").query_one, "")

            msg = (f"[bold green]✓ Embedded {result.payload_bits:,} bits.[/] "
                   f"PSNR={result.psnr_db:.2f}dB  SSIM={result.ssim:.5f}")
            self._log(msg)

            if output_path:
                self._log(f"[green]Saved → {output_path}[/]")
            else:
                save_path = Path(params["carrier"]).with_stem(
                    Path(params["carrier"]).stem + "_stego"
                ).with_suffix(".png")
                save_path.write_bytes(result.stego_bytes)
                self._log(f"[green]Saved → {save_path}[/]")

        except Exception as exc:
            self._log(f"[bold red]✗ Embed failed:[/] {exc}")

    # ------------------------------------------------------------------
    # Extract handler
    # ------------------------------------------------------------------

    def _handle_extract(self, result: dict | None) -> None:
        if not result:
            return
        if not result["stego"]:
            self._log("[red]✗ Stego path required.[/]")
            return
        self._do_extract(result)

    @work(thread=True)
    def _do_extract(self, params: dict) -> None:
        _LEVELS = {"low": SecurityLevel.LOW, "medium": SecurityLevel.MEDIUM,
                   "high": SecurityLevel.HIGH}
        try:
            stego_bytes = Path(params["stego"]).read_bytes()
            level       = _LEVELS.get(params["level"].lower(), SecurityLevel.MEDIUM)

            self._log(f"[cyan]Extracting from {Path(params['stego']).name}…[/]")

            result = self._engine.extract(
                stego_bytes,
                method=params["method"],
                password=params["password"],
                security_level=level,
            )

            out_path = params.get("output", "recovered_payload.bin")
            if out_path:
                Path(out_path).write_bytes(result.payload)
                self._log(f"[green]✓ Recovered {len(result.payload):,} bytes → {out_path}[/]")
            else:
                self._log(f"[green]✓ Recovered {len(result.payload):,} bytes.[/]")

            # Try to show as text if small and valid UTF-8
            try:
                text = result.payload.decode("utf-8")
                if len(text) < 500:
                    self.call_from_thread(
                        self.query_one("#results_area", Static).update,
                        f"[bold]Recovered text:[/]\n\n{text}"
                    )
            except UnicodeDecodeError:
                pass

        except Exception as exc:
            self._log(f"[bold red]✗ Extract failed:[/] {exc}")

    # ------------------------------------------------------------------
    # Analysis handler
    # ------------------------------------------------------------------

    @work(thread=True)
    def _run_analysis(self, file_path: Path) -> None:
        try:
            self._log(f"[cyan]Analysing {file_path.name}…[/]")
            img_bytes = file_path.read_bytes()

            # Load image
            try:
                pil_img = Image.open(io.BytesIO(img_bytes))
                image   = np.array(pil_img, dtype=np.uint8)
            except Exception as exc:
                self._log(f"[red]Could not load image: {exc}[/]")
                return

            bundle = self._analyser.analyse(image, file_path)

            self.call_from_thread(
                self.query_one("#metrics", MetricsPanel).update_analysis, bundle
            )

            colour = {"CLEAN": "green", "SUSPICIOUS": "yellow",
                      "STEGO_DETECTED": "red"}.get(bundle.overall_verdict, "white")
            self._log(
                f"[bold {colour}]Verdict: {bundle.overall_verdict}[/] "
                f"(confidence {bundle.overall_confidence:.1%})"
            )
            for r in bundle.results:
                icon = "✓" if r.triggered else "·"
                col  = "red" if r.triggered else "dim"
                self._log(f"  [{col}]{icon} {r.detector}: {r.metric_value:.4f}[/]")

            self.call_from_thread(
                self.query_one("#tabs").query(".").first
            )

        except Exception as exc:
            self._log(f"[bold red]✗ Analysis failed:[/] {exc}")

    # ------------------------------------------------------------------
    # Capacity handler
    # ------------------------------------------------------------------

    @work(thread=True)
    def _run_capacity(self, file_path: Path) -> None:
        try:
            self._log(f"[cyan]Estimating capacity for {file_path.name}…[/]")
            report = self._engine.estimate_capacity(file_path)
            self.call_from_thread(
                self.query_one("#metrics", MetricsPanel).update_capacity, report
            )
            self._log(
                f"[green]Capacity:[/] {report.safe_bytes:,} bytes "
                f"(method={report.method.value})"
            )
        except Exception as exc:
            self._log(f"[bold red]✗ Capacity failed:[/] {exc}")

    # ------------------------------------------------------------------
    # Progress callback (called from engine on main thread-safe way)
    # ------------------------------------------------------------------

    def _on_progress(self, stage: str, fraction: float) -> None:
        try:
            self.query_one("#progress_bar", ProgressBar).update(
                progress=int(fraction * 100)
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log(self, message: str) -> None:
        """Write to the right-panel log from any thread."""
        try:
            log = self.query_one("#op_log", RichLog)
            self.call_from_thread(log.write, message)
        except Exception:
            # If not in a thread, write directly
            try:
                self.query_one("#op_log", RichLog).write(message)
            except Exception:
                pass


def run_tui() -> None:
    """Entry point for the TUI."""
    app = StegaVaultApp()
    app.run()


if __name__ == "__main__":
    run_tui()
