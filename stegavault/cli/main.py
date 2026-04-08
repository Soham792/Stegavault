"""
stegavault.cli.main
--------------------
StegaVault command-line interface.

Commands
--------
    stegavault embed    --carrier image.png --payload secret.pdf --method adaptive_lsb
    stegavault extract  --stego output.png --output recovered.pdf
    stegavault analyze  --file suspicious.jpg --report report.pdf
    stegavault capacity --carrier image.png --method adaptive_lsb
    stegavault methods  (list all registered methods)
    stegavault ai-check (check which AI backends are available)

All commands support:
    --json     Machine-readable JSON output (for scripting / CI)
    --quiet    Suppress progress output
    --level    Security level: low / medium / high  (default: medium)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich import print as rprint

from stegavault.analysis import StegAnalyser
from stegavault.core.engine import StegaCore
from stegavault.core.models import EmbedMethod, SecurityLevel
from stegavault.utils.image_io import load_image

console = Console()
err_console = Console(stderr=True, style="bold red")

# Security level option shared across commands
_LEVEL_OPTION = click.option(
    "--level", "-l",
    type=click.Choice(["low", "medium", "high"], case_sensitive=False),
    default="medium",
    show_default=True,
    help="Security / imperceptibility level.",
)

_LEVEL_MAP = {
    "low":    SecurityLevel.LOW,
    "medium": SecurityLevel.MEDIUM,
    "high":   SecurityLevel.HIGH,
}


def _make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
        transient=True,
    )


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="stegavault")
def cli() -> None:
    """
    \b
    ╔═══════════════════════════════════════╗
    ║  StegaVault — Steganography Toolkit  ║
    ║  Research-grade • Embed • Detect      ║
    ╚═══════════════════════════════════════╝

    Embed secrets, detect hidden content, generate forensic reports.
    Use --help on any sub-command for details.
    """


# ---------------------------------------------------------------------------
# stegavault embed
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--carrier", "-c", required=True, type=click.Path(exists=True),
              help="Cover image file (PNG, BMP, TIFF recommended).")
@click.option("--payload", "-p", required=True, type=click.Path(exists=True),
              help="File to hide inside the carrier.")
@click.option("--output", "-o", type=click.Path(), default=None,
              help="Output stego file path.  Defaults to <carrier>_stego.png.")
@click.option("--method", "-m", default="adaptive_lsb", show_default=True,
              help="Embedding method ID (see `stegavault methods`).")
@click.option("--key", "-k", default="", prompt=False,
              hide_input=True,
              help="Encryption password.")
@_LEVEL_OPTION
@click.option("--json", "output_json", is_flag=True, help="Output JSON result.")
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress output.")
def embed(
    carrier: str,
    payload: str,
    output: str | None,
    method: str,
    key: str,
    level: str,
    output_json: bool,
    quiet: bool,
) -> None:
    """Embed a payload file into a carrier image."""
    carrier_path = Path(carrier)
    payload_bytes = Path(payload).read_bytes()
    output_path = Path(output) if output else carrier_path.with_stem(
        carrier_path.stem + "_stego"
    ).with_suffix(".png")

    def _progress(stage: str, fraction: float) -> None:
        if not quiet and not output_json:
            pass  # Rich progress is shown via context manager below

    engine = StegaCore(progress_callback=_progress)

    try:
        if not quiet and not output_json:
            with _make_progress() as progress:
                task = progress.add_task("Embedding…", total=100)
                def _cb(stage: str, fraction: float) -> None:
                    progress.update(task, completed=int(fraction * 100),
                                    description=stage)
                engine._cb = _cb
                result = engine.embed(
                    carrier_path, payload_bytes,
                    method=method, password=key,
                    output_path=output_path,
                    security_level=_LEVEL_MAP[level],
                )
        else:
            result = engine.embed(
                carrier_path, payload_bytes,
                method=method, password=key,
                output_path=output_path,
                security_level=_LEVEL_MAP[level],
            )
    except Exception as exc:
        err_console.print(f"✗ Embed failed: {exc}")
        sys.exit(1)

    if output_json:
        click.echo(json.dumps({
            "success":    True,
            "output":     str(output_path),
            "method":     result.method.value,
            "psnr_db":    result.psnr_db,
            "ssim":       result.ssim,
            "payload_bits": result.payload_bits,
        }, indent=2))
    else:
        console.print(Panel(
            f"[green]✓ Embedded successfully[/green]\n"
            f"Output:   [bold]{output_path}[/bold]\n"
            f"Method:   {result.method.value}\n"
            f"PSNR:     {result.psnr_db:.2f} dB\n"
            f"SSIM:     {result.ssim:.6f}\n"
            f"Payload:  {result.payload_bits:,} bits embedded",
            title="[bold green]StegaVault — Embed[/bold green]",
        ))


# ---------------------------------------------------------------------------
# stegavault extract
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--stego",  "-s", required=True, type=click.Path(exists=True),
              help="Stego image file to extract from.")
@click.option("--output", "-o", type=click.Path(), default=None,
              help="Write recovered payload here.")
@click.option("--method", "-m", default="adaptive_lsb", show_default=True,
              help="Method used during embedding.")
@click.option("--key",    "-k", default="", prompt=False,
              hide_input=True, help="Decryption password.")
@_LEVEL_OPTION
@click.option("--json", "output_json", is_flag=True)
def extract(
    stego: str,
    output: str | None,
    method: str,
    key: str,
    level: str,
    output_json: bool,
) -> None:
    """Extract a hidden payload from a stego image."""
    engine = StegaCore()
    try:
        result = engine.extract(
            Path(stego), method=method, password=key,
            security_level=_LEVEL_MAP[level],
        )
    except Exception as exc:
        err_console.print(f"✗ Extraction failed: {exc}")
        sys.exit(1)

    if output:
        Path(output).write_bytes(result.payload)
        if output_json:
            click.echo(json.dumps({"success": True, "output": output,
                                   "bytes": len(result.payload)}))
        else:
            console.print(f"[green]✓ Recovered {len(result.payload):,} bytes → {output}[/green]")
    else:
        # Print to stdout (useful for text payloads in pipes)
        sys.stdout.buffer.write(result.payload)


# ---------------------------------------------------------------------------
# stegavault analyze
# ---------------------------------------------------------------------------

@cli.command("analyze")
@click.option("--file", "target_file", required=True, type=click.Path(exists=True),
              help="Image file to analyse.")
@click.option("--gradcam", type=click.Path(), default=None,
              help="Optional path to save a Grad-CAM heatmap PNG.")
@click.option("--json", "output_json", is_flag=True)
def analyze(target_file: str, gradcam: str | None, output_json: bool) -> None:
    """Run steganalysis on an image using the backend detector pipeline."""
    file_path = Path(target_file)
    heatmap_path = Path(gradcam) if gradcam else None

    try:
        image, _ = load_image(file_path)
        bundle = StegAnalyser().analyse(
            image,
            file_path=file_path,
            gradcam_output_path=heatmap_path,
        )
    except Exception as exc:
        err_console.print(f"âœ— Analysis failed: {exc}")
        sys.exit(1)

    payload = {
        "file": str(file_path),
        "verdict": bundle.overall_verdict,
        "confidence": bundle.overall_confidence,
        "estimated_payload_bytes": bundle.estimated_payload_bytes,
        "metrics": bundle.metrics,
        "detectors": [
            {
                "name": r.detector,
                "triggered": r.triggered,
                "confidence": r.confidence,
                "metric": r.metric_name,
                "value": r.metric_value,
                "threshold": r.threshold,
                "interpretation": r.interpretation,
            }
            for r in bundle.results
        ],
        "gradcam_path": (
            str(heatmap_path)
            if heatmap_path and heatmap_path.exists()
            else None
        ),
    }

    if output_json:
        click.echo(json.dumps(payload, indent=2))
        return

    summary = (
        f"Verdict:      [bold]{bundle.overall_verdict}[/bold]\n"
        f"Confidence:   {bundle.overall_confidence:.3f}\n"
        f"Detectors:    {len(bundle.results)}\n"
        f"Payload est.: {bundle.estimated_payload_bytes or 0} bytes"
    )
    console.print(Panel(summary, title=f"[bold]Analysis â€” {file_path.name}[/bold]"))

    table = Table(title="Detector Results", show_lines=True)
    table.add_column("Detector", style="cyan", no_wrap=True)
    table.add_column("Triggered", justify="center")
    table.add_column("Confidence", justify="right")
    table.add_column("Metric", style="dim")
    table.add_column("Value", justify="right")
    for result in bundle.results:
        table.add_row(
            result.detector,
            "yes" if result.triggered else "no",
            f"{result.confidence:.3f}",
            result.metric_name,
            f"{result.metric_value:.6f}",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# stegavault capacity
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--carrier", "-c", required=True, type=click.Path(exists=True))
@click.option("--method",  "-m", default="adaptive_lsb", show_default=True)
@_LEVEL_OPTION
@click.option("--json", "output_json", is_flag=True)
def capacity(carrier: str, method: str, level: str, output_json: bool) -> None:
    """Estimate how many bytes can be hidden in a carrier."""
    engine = StegaCore()
    try:
        report = engine.estimate_capacity(
            Path(carrier), method=method,
            security_level=_LEVEL_MAP[level],
        )
    except Exception as exc:
        err_console.print(f"✗ {exc}")
        sys.exit(1)

    if output_json:
        click.echo(json.dumps({
            "method":       report.method.value,
            "safe_bytes":   report.safe_bytes,
            "safe_bits":    report.safe_bits,
            "max_bits":     report.max_bits,
            "psnr_est_db":  report.psnr_estimate_db,
            "ssim_est":     report.ssim_estimate,
            "notes":        report.notes,
        }, indent=2))
    else:
        console.print(Panel(
            f"Method:       [bold]{report.method.value}[/bold]\n"
            f"Safe payload: [green]{report.safe_bytes:,} bytes "
            f"({report.safe_bits:,} bits)[/green]\n"
            f"Max payload:  {report.max_bits:,} bits (LOW security)\n"
            f"PSNR est.:    {report.psnr_estimate_db:.1f} dB\n"
            f"SSIM est.:    {report.ssim_estimate:.4f}\n"
            + ("\n".join(f"⚠  {n}" for n in report.notes) if report.notes else ""),
            title=f"[bold]Capacity Report — {Path(carrier).name}[/bold]",
        ))


# ---------------------------------------------------------------------------
# stegavault methods
# ---------------------------------------------------------------------------

@cli.command("methods")
def list_methods() -> None:
    """List all registered embedding methods."""
    from stegavault.methods.registry import list_methods as _list
    methods = _list()
    table = Table(title="StegaVault — Registered Methods", show_lines=True)
    table.add_column("ID",          style="cyan",  no_wrap=True)
    table.add_column("Name",        style="bold")
    table.add_column("Carriers",    style="dim")
    table.add_column("Description")
    for m in methods:
        table.add_row(m["id"], m["name"], m["carriers"], m["description"])
    console.print(table)


# ---------------------------------------------------------------------------
# stegavault ai-check
# ---------------------------------------------------------------------------

@cli.command("ai-check")
@click.option("--json", "output_json", is_flag=True)
def ai_check(output_json: bool) -> None:
    """Check which AI backends are currently available."""
    from stegavault.ai.backend import StegaAI
    ai = StegaAI()
    status = ai.health_check()

    if output_json:
        click.echo(json.dumps(status, indent=2))
    else:
        table = Table(title="AI Backend Status")
        table.add_column("Backend",   style="bold")
        table.add_column("Available", justify="center")
        for name, available in status.items():
            icon = "[green]✓[/green]" if available else "[red]✗[/red]"
            table.add_row(name, icon)
        console.print(table)
        if not status.get("ollama"):
            console.print(
                "[yellow]Tip:[/yellow] Install Ollama for fully offline AI: "
                "https://ollama.com  then run: [bold]ollama pull deepseek-r1:7b[/bold]"
            )


if __name__ == "__main__":
    cli()
