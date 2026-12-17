"""Standalone pure-Python dashboard asset modules (HTML shell, CSS, JS) for wheel & zipimport portability."""
from __future__ import annotations

from v3._dashboard.assets.app_js import DASHBOARD_JS
from v3._dashboard.assets.html_shell import DASHBOARD_HTML
from v3._dashboard.assets.styles import DASHBOARD_CSS

__all__ = ["DASHBOARD_CSS", "DASHBOARD_HTML", "DASHBOARD_JS"]
