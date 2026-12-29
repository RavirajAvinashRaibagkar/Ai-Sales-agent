"""Pytest configuration for Windows asyncio compatibility."""

from __future__ import annotations

import asyncio
import pytest
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@pytest.fixture(autouse=True)
def _test_crm_records(monkeypatch):
    """Give newly registered test organizations the CRM records the tests rely on."""
    from app.auth import router as auth_router
    from tests.fixtures.crm_data import seed_demo_crm_for_org

    original = auth_router._issue_session_tokens
    new_orgs: list[str] = []

    def issue(**kwargs):
        new_orgs.append(kwargs["user"].organization_id)
        return original(**kwargs)

    register = auth_router.get_session_factory

    class _Factory:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self):
            return self.inner()

        def begin(self):
            from contextlib import contextmanager

            @contextmanager
            def scope():
                with self.inner.begin() as session:
                    yield session
                while new_orgs:
                    seed_demo_crm_for_org(new_orgs.pop())

            return scope()

    monkeypatch.setattr(auth_router, "_issue_session_tokens", issue)
    monkeypatch.setattr(auth_router, "get_session_factory", lambda: _Factory(register()))
