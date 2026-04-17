from __future__ import annotations


class ReconciliationService:
    def __init__(self):
        self.balance_changed = False

    def mark_balance_changed(self) -> None:
        self.balance_changed = True

    async def reconcile(self) -> None:
        self.balance_changed = False
