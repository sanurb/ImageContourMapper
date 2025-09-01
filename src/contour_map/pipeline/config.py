"""
Configuration loading and validation.

This module handles YAML configuration files with comprehensive
validation and provides sensible defaults.
"""

from pathlib import Path
from typing import Any

import yaml

from ..errors import ConfigError, ConfigFileError, ConfigValidationError


def load_config(config_path: Path | None = None) -> "ProcessingParams":
    """
    Load configuration from YAML file or use defaults.

    Args:
        config_path: Path to YAML configuration file (None for defaults)

    Returns:
        Validated processing parameters

    Raises:
        ConfigFileError: If config file cannot be loaded
        ConfigValidationError: If config values are invalid
    """
    # Import here to avoid circular imports
    from ..types import ProcessingParams

    if config_path is None:
        # Use default configuration
        return ProcessingParams()

    if not config_path.exists():
        raise ConfigFileError(str(config_path), "Configuration file does not exist")

    try:
        # Load YAML file
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)

        if config_data is None:
            config_data = {}

        if not isinstance(config_data, dict):
            raise ConfigFileError(
                str(config_path),
                f"Expected YAML object, got {type(config_data)}"
            )

        # Create ProcessingParams with loaded data
        try:
            return ProcessingParams(**config_data)
        except Exception as e:
            raise ConfigValidationError("config_file", str(config_path), str(e))

    except yaml.YAMLError as e:
        raise ConfigFileError(str(config_path), f"YAML parsing error: {e}") from e
    except ConfigValidationError:
        raise
    except Exception as e:
        raise ConfigFileError(str(config_path), f"Unexpected error: {e}") from e


def save_config(params: "ProcessingParams", config_path: Path) -> None:
    """
    Save configuration to YAML file.

    Args:
        params: Processing parameters to save
        config_path: Output path for YAML file

    Raises:
        ConfigFileError: If config cannot be saved
    """
    try:
        # Ensure output directory exists
        config_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to dictionary and write YAML
        config_data = params.model_dump()

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(
                config_data,
                f,
                default_flow_style=False,
                sort_keys=True,
                indent=2
            )

    except Exception as e:
        raise ConfigFileError(str(config_path), f"Failed to save config: {e}") from e


def get_default_config_path() -> Path:
    """
    Get the path to the default configuration file.

    Returns:
        Path to default config file
    """
    # Look for config in several locations
    possible_paths = [
        Path("config/default.yaml"),
        Path("default.yaml"),
        Path.cwd() / "config" / "default.yaml",
    ]

    for path in possible_paths:
        if path.exists():
            return path

    # If no config file found, return the preferred location
    return Path("config/default.yaml")


def validate_config_file(config_path: Path) -> dict[str, Any]:
    """
    Validate a configuration file and return validation results.

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary with validation results:
        - 'valid': bool indicating if config is valid
        - 'errors': list of error messages
        - 'warnings': list of warning messages
        - 'params': ProcessingParams object if valid
    """
    result = {
        'valid': False,
        'errors': [],
        'warnings': [],
        'params': None
    }

    try:
        params = load_config(config_path)
        result['valid'] = True
        result['params'] = params

        # Check for potential warnings
        if params.sigma == 0:
            result['warnings'].append("sigma=0 disables smoothing")

        if params.canny_high - params.canny_low < 50:
            result['warnings'].append("Small Canny threshold gap may produce noisy edges")

        if len(params.levels) > 10:
            result['warnings'].append("Large number of contour levels may slow processing")

    except (ConfigFileError, ConfigValidationError) as e:
        result['errors'].append(str(e))
    except Exception as e:
        result['errors'].append(f"Unexpected validation error: {e}")

    return result


def merge_configs(base_params: "ProcessingParams", overrides: dict[str, Any]) -> "ProcessingParams":
    """
    Merge configuration overrides with base parameters.

    Args:
        base_params: Base processing parameters
        overrides: Dictionary of parameter overrides

    Returns:
        New ProcessingParams with overrides applied

    Raises:
        ConfigValidationError: If overrides are invalid
    """
    # Import here to avoid circular imports
    from ..types import ProcessingParams

    try:
        # Convert base params to dict and apply overrides
        base_dict = base_params.model_dump()
        base_dict.update(overrides)

        # Create new params with merged values
        return ProcessingParams(**base_dict)

    except Exception as e:
        raise ConfigValidationError("overrides", str(overrides), str(e)) from e


def create_config_template(output_path: Path) -> None:
    """
    Create a configuration template file with documentation.

    Args:
        output_path: Path for template file

    Raises:
        ConfigFileError: If template cannot be created
    """
    # Import here to avoid circular imports
    from ..types import ProcessingParams

    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Create default params for template
        default_params = ProcessingParams()

        # Build template with comments
        template_lines = [
            "# Contour Mapping Configuration Template",
            "# All parameters are optional - remove any you want to use defaults for",
            "",
            "# Gaussian smoothing parameter (>= 0.0, higher = more smoothing)",
            f"sigma: {default_params.sigma}",
            "",
            "# Sobel gradient kernel size (3, 5, or 7)",
            f"sobel_ksize: {default_params.sobel_ksize}",
            "",
            "# Canny edge detection thresholds (0-255, low < high)",
            f"canny_low: {default_params.canny_low}",
            f"canny_high: {default_params.canny_high}",
            "",
            "# Intensity levels for contour extraction (0-255)",
            f"levels: {default_params.levels}",
            "",
            "# UI and processing options",
            f"downsample_for_preview: {default_params.downsample_for_preview}",
            "",
            "# Export settings",
            f"export_dpi: {default_params.export_dpi}",
            f"export_quality: {default_params.export_quality}",
            "",
            "# Processing limits",
            f"max_image_size_mb: {default_params.max_image_size_mb}",
            f"cache_max_size: {default_params.cache_max_size}",
        ]

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(template_lines) + '\n')

    except Exception as e:
        raise ConfigFileError(str(output_path), f"Failed to create template: {e}") from e
