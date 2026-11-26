"""Local hybrid single-page demo webapp for SENTRY facial recognition (mock/demo harness)."""
from .backend import DemoRuntime, create_demo_server

__all__ = ["DemoRuntime", "create_demo_server"]
