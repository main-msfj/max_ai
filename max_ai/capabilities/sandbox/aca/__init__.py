"""Sandbox in Azure Container Apps, one per user, its workspace in the user's Blob container."""

from .layout import AcaSandbox, AcaSandboxConfig

__all__ = ["AcaSandbox", "AcaSandboxConfig"]
