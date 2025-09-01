"""
Main CLI entry point for contour mapping.

Provides command-line interface for batch processing images
with configurable parameters and multiple export formats.
"""

import sys
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import Progress, TaskID
from rich.table import Table

# Import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from contour_map.errors import ContourMapError
from contour_map.io import contours_to_json, contours_to_svg, read_grayscale, write_png
from contour_map.pipeline import load_config, process_with_cache
from contour_map.pipeline.runner import create_processing_metadata

app = typer.Typer(
    name="contour-map",
    help="Interactive contour mapping and edge detection for images",
    add_completion=False,
)

console = Console()


@app.command()
def run(
    input_path: Path = typer.Argument(..., help="Input image path"),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML file"),
    output_dir: Path = typer.Option(Path("outputs"), "--outdir", "-o", help="Output directory"),
    formats: List[str] = typer.Option(["png", "svg", "json"], "--formats", "-f", help="Export formats"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
) -> None:
    """
    Process a single image and export contours.

    Supported formats: png, svg, json
    """
    try:
        # Validate input
        if not input_path.exists():
            console.print(f"[red]Error: Input file not found: {input_path}[/red]")
            raise typer.Exit(1)

        # Load configuration
        if verbose:
            console.print(f"Loading configuration from {config_path or 'defaults'}")

        params = load_config(config_path)

        # Read image
        if verbose:
            console.print(f"Reading image: {input_path}")

        image = read_grayscale(input_path)

        if verbose:
            console.print(f"Image loaded: {image.shape[1]}x{image.shape[0]} pixels")

        # Process image
        if verbose:
            console.print("Processing image...")

        with console.status("Processing..."):
            result = process_with_cache(image, params)

        if verbose:
            console.print(f"Processing completed in {result.processing_time_ms:.1f}ms")
            console.print(f"Found {result.total_contours} contours across {len(result.contours_by_level)} levels")

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate output filenames
        base_name = input_path.stem
        outputs_created = []

        # Export in requested formats
        metadata = create_processing_metadata(image, params, result)

        for format_name in formats:
            if format_name.lower() == "png":
                output_path = output_dir / f"{base_name}_contours.png"
                if not output_path.exists() or force:
                    # For CLI, we'll create a simple overlay (would need viz module for full implementation)
                    write_png(output_path, result.original)  # Simplified for now
                    outputs_created.append(output_path)
                    if verbose:
                        console.print(f"PNG exported: {output_path}")

            elif format_name.lower() == "svg":
                output_path = output_dir / f"{base_name}_contours.svg"
                if not output_path.exists() or force:
                    contours_to_svg(
                        result.contours_by_level,
                        image.shape[1],
                        image.shape[0],
                        output_path
                    )
                    outputs_created.append(output_path)
                    if verbose:
                        console.print(f"SVG exported: {output_path}")

            elif format_name.lower() == "json":
                output_path = output_dir / f"{base_name}_contours.json"
                if not output_path.exists() or force:
                    contours_to_json(result.contours_by_level, metadata, output_path)
                    outputs_created.append(output_path)
                    if verbose:
                        console.print(f"JSON exported: {output_path}")

            else:
                console.print(f"[yellow]Warning: Unknown format '{format_name}', skipping[/yellow]")

        # Summary
        console.print(f"[green]✓ Processing complete![/green]")
        console.print(f"Created {len(outputs_created)} output files in {output_dir}")

        if verbose:
            # Show statistics table
            table = Table(title="Processing Results")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="magenta")

            table.add_row("Processing Time", f"{result.processing_time_ms:.1f} ms")
            table.add_row("Total Contours", str(result.total_contours))
            table.add_row("Contour Levels", str(len(result.contours_by_level)))
            table.add_row("Image Size", f"{image.shape[1]}×{image.shape[0]}")

            console.print(table)

    except ContourMapError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)


@app.command()
def batch(
    input_glob: str = typer.Argument(..., help="Input image glob pattern (e.g., 'images/*.png')"),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML file"),
    output_dir: Path = typer.Option(Path("outputs"), "--outdir", "-o", help="Output directory"),
    formats: List[str] = typer.Option(["png", "svg", "json"], "--formats", "-f", help="Export formats"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
    max_workers: int = typer.Option(1, "--workers", "-w", help="Number of parallel workers"),
) -> None:
    """
    Process multiple images matching a glob pattern.
    """
    import glob

    try:
        # Find matching files
        image_paths = [Path(p) for p in glob.glob(input_glob)]

        if not image_paths:
            console.print(f"[red]No images found matching pattern: {input_glob}[/red]")
            raise typer.Exit(1)

        console.print(f"Found {len(image_paths)} images to process")

        # Load configuration
        params = load_config(config_path)

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Process images with progress bar
        with Progress() as progress:
            task = progress.add_task("Processing images...", total=len(image_paths))

            successful = 0
            failed = 0

            for image_path in image_paths:
                try:
                    # Read and process image
                    image = read_grayscale(image_path)
                    result = process_with_cache(image, params)

                    # Export in requested formats
                    metadata = create_processing_metadata(image, params, result)
                    base_name = image_path.stem

                    for format_name in formats:
                        if format_name.lower() == "png":
                            output_path = output_dir / f"{base_name}_contours.png"
                            if not output_path.exists() or force:
                                write_png(output_path, result.original)

                        elif format_name.lower() == "svg":
                            output_path = output_dir / f"{base_name}_contours.svg"
                            if not output_path.exists() or force:
                                contours_to_svg(
                                    result.contours_by_level,
                                    image.shape[1],
                                    image.shape[0],
                                    output_path
                                )

                        elif format_name.lower() == "json":
                            output_path = output_dir / f"{base_name}_contours.json"
                            if not output_path.exists() or force:
                                contours_to_json(result.contours_by_level, metadata, output_path)

                    successful += 1

                    if verbose:
                        console.print(f"✓ Processed: {image_path.name}")

                except Exception as e:
                    failed += 1
                    console.print(f"[red]✗ Failed: {image_path.name} - {e}[/red]")

                progress.advance(task)

        # Summary
        console.print(f"[green]Batch processing complete![/green]")
        console.print(f"Successful: {successful}, Failed: {failed}")

    except Exception as e:
        console.print(f"[red]Batch processing error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def config(
    template: bool = typer.Option(False, "--template", help="Create configuration template"),
    validate: Optional[Path] = typer.Option(None, "--validate", help="Validate configuration file"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output path for template"),
) -> None:
    """
    Configuration management commands.
    """
    from contour_map.pipeline.config import create_config_template, validate_config_file

    try:
        if template:
            output_path = output or Path("config_template.yaml")
            create_config_template(output_path)
            console.print(f"[green]Configuration template created: {output_path}[/green]")

        elif validate:
            if not validate.exists():
                console.print(f"[red]Configuration file not found: {validate}[/red]")
                raise typer.Exit(1)

            result = validate_config_file(validate)

            if result['valid']:
                console.print(f"[green]✓ Configuration is valid: {validate}[/green]")

                if result['warnings']:
                    console.print("[yellow]Warnings:[/yellow]")
                    for warning in result['warnings']:
                        console.print(f"  - {warning}")
            else:
                console.print(f"[red]✗ Configuration is invalid: {validate}[/red]")
                console.print("[red]Errors:[/red]")
                for error in result['errors']:
                    console.print(f"  - {error}")
                raise typer.Exit(1)

        else:
            console.print("Use --template to create a template or --validate to check a config file")

    except Exception as e:
        console.print(f"[red]Configuration error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Show version information."""
    from contour_map import __version__
    console.print(f"contour-map version {__version__}")


if __name__ == "__main__":
    app()
