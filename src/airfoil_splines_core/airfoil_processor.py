"""Headless airfoil coordinate loader and normalized reference container."""
from __future__ import annotations

from pathlib import Path

from airfoil_splines_core.data_loader import parse_airfoil_data


class AirfoilProcessor:
    """Load normalized airfoil surfaces and reference data (no UI dependencies)."""

    def __init__(self, logger_func=print):
        self.upper_data = None
        self.lower_data = None
        self._te_thickness = 0.0
        self.logger_func = logger_func
        self.airfoil_name = ""

    def load_airfoil_data_and_initialize_model(self, file_path):
        """File convenience wrapper around the in-memory loader."""
        return self.load_text(Path(file_path).read_text(encoding="utf-8-sig", errors="replace"))

    def load_text(self, text):
        """Load and normalize airfoil coordinates from Selig or Lednicer text."""
        self.upper_data = None
        self.lower_data = None
        self._te_thickness = 0.0

        try:
            upper, lower, airfoil_name, _blunt_te, te_thickness = parse_airfoil_data(
                text,
                logger_func=self.logger_func,
                repanel_input=False,
            )
            self.upper_data = upper
            self.lower_data = lower
            self.airfoil_name = airfoil_name
            self._te_thickness = te_thickness
            self.logger_func("Airfoil data loaded.")
            return True
        except Exception as exc:
            self.logger_func(f"Failed to load or initialize airfoil data: {exc}")
            return False

    def error_reference_data(self):
        """Return normalized original coordinates for fitting and error reporting."""
        return self.upper_data, self.lower_data

    def get_te_thickness(self):
        return self._te_thickness
