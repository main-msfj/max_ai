"""Where what each user spends is counted. ``BudgetMiddleware`` has the limits."""

from .local import LocalQuotaStore
from .mongodb import MongoDBQuotaStore

__all__ = ["LocalQuotaStore", "MongoDBQuotaStore"]
