"""CRM records used by tests only. The application ships with no data."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import select

from app.database.api_store import get_session_factory
from app.database.models.orm_models import Customer, Deal, Interaction, Lead

_SEED_LEADS: dict[str, dict[str, Any]] = {
    "LEAD-001": {
        "lead_id": "LEAD-001",
        "company_name": "Meridian Financial Group",
        "industry": "Financial Services",
        "company_size": "500-1000 employees",
        "annual_revenue": 85_000_000.0,
        "contact_name": "Elena Vance",
        "contact_email": "e.vance@meridianfg.com",
        "contact_title": "VP of Sales Operations",
        "pain_points": [
            "Manual sales reporting taking 3 days per month per rep",
            "No real-time pipeline visibility for leadership",
            "Inconsistent forecast accuracy (±40%)",
            "CRM data quality issues — reps not updating records",
            "Cannot correlate sales activity to revenue outcomes",
        ],
        "budget_range": "$150,000 - $300,000 annually",
        "timeline": "Q1 next year — board mandate for modernization",
        "current_solution": "Excel spreadsheets + Salesforce basic reporting",
        "status": "qualified",
        "score": 82,
        "metadata": {
            "source": "inbound_demo_request",
            "assigned_rep": "Alex Thompson",
            "last_contact": "2024-01-15",
        },
    },
    "LEAD-002": {
        "lead_id": "LEAD-002",
        "company_name": "TechVenture Startup",
        "industry": "SaaS",
        "company_size": "10-50 employees",
        "annual_revenue": 2_500_000.0,
        "contact_name": "Marcus Rivera",
        "contact_email": "marcus@techventure.io",
        "contact_title": "CEO",
        "pain_points": [
            "No formal sales process",
            "Using spreadsheets for deal tracking",
        ],
        "budget_range": None,  # Budget unknown
        "timeline": None,  # Timeline unknown
        "current_solution": "Google Sheets + Gmail",
        "status": "new",
        "score": 41,
        "metadata": {
            "source": "cold_outreach",
            "assigned_rep": "Jordan Kim",
            "last_contact": "2024-01-08",
        },
    },
}

_SEED_CUSTOMERS: dict[str, dict[str, Any]] = {
    "CUSTOMER-001": {
        "customer_id": "CUSTOMER-001",
        "company_name": "Apex Manufacturing Corp",
        "industry": "Manufacturing",
        "contract_value": 220_000.0,
        "contact_name": "David Park",
        "contact_email": "d.park@apexmfg.com",
        "account_manager": "Alex Thompson",
        "products": ["SalesReportPro", "PipelineAnalytics", "ForecastAI"],
        "metadata": {
            "renewal_date": "2024-12-01",
            "health_score": 87,
            "nps": 9,
        },
    },
}

_SEED_DEALS: dict[str, dict[str, Any]] = {
    "DEAL-001": {
        "deal_id": "DEAL-001",
        "name": "Meridian Financial Group — Sales Intelligence Platform",
        "stage": "proposal",
        "value": 240_000.0,
        "currency": "USD",
        "lead_id": "LEAD-001",
        "customer_id": None,
        "probability": 0.65,
        "close_date": "2024-03-31",
        "metadata": {
            "next_step": "Present proposal to CTO and VP Sales",
            "competitors": ["Tableau", "Power BI", "Clari"],
            "champion": "Elena Vance",
        },
    },
}

_SEED_INTERACTIONS: list[dict[str, Any]] = [
    {
        "interaction_id": "INT-001",
        "type": "meeting",
        "subject": "Discovery Call — Meridian Financial Group",
        "notes": (
            "Met with Elena Vance and her team. Key pain points: manual reporting, "
            "no pipeline visibility. They currently spend 3 days/month per rep on "
            "Excel-based reports. Leadership cannot get real-time forecasts. "
            "Budget approved in principle — $150K-$300K range. Timeline: Q1 next year "
            "due to board mandate. Strong champion in Elena. Technical evaluator is "
            "CTO James Liu."
        ),
        "occurred_at": "2024-01-15",
        "lead_id": "LEAD-001",
        "customer_id": None,
    },
    {
        "interaction_id": "INT-002",
        "type": "email",
        "subject": "Follow-up: Product Demo Scheduled",
        "notes": "Confirmed product demo for Jan 22. Elena forwarded to James Liu (CTO). Decision expected by Feb 15.",
        "occurred_at": "2024-01-16",
        "lead_id": "LEAD-001",
        "customer_id": None,
    },
    {
        "interaction_id": "INT-003",
        "type": "call",
        "subject": "Technical Evaluation Call with CTO",
        "notes": (
            "James Liu reviewed technical requirements. Main concerns: data security, "
            "GDPR compliance, API integrations with existing Salesforce instance. "
            "Requested security documentation and compliance certificates."
        ),
        "occurred_at": "2024-01-22",
        "lead_id": "LEAD-001",
        "customer_id": None,
    },
]


def seed_demo_crm_for_org(organization_id: str) -> None:
    """Seed initial CRM leads/customers/deals/interactions for an organization if none exist."""
    factory = get_session_factory()
    with factory.begin() as session:
        existing = session.scalar(select(Lead.id).limit(1))
        if existing is not None:
            return
        for lead_id, data in _SEED_LEADS.items():
            session.add(
                Lead(
                    id=lead_id,
                    organization_id=organization_id,
                    company_name=data["company_name"],
                    industry=data.get("industry"),
                    company_size=data.get("company_size"),
                    annual_revenue=data.get("annual_revenue"),
                    contact_name=data.get("contact_name"),
                    contact_email=data.get("contact_email"),
                    contact_title=data.get("contact_title"),
                    pain_points=data.get("pain_points", []),
                    budget_range=data.get("budget_range"),
                    timeline=data.get("timeline"),
                    current_solution=data.get("current_solution"),
                    status=data.get("status", "new"),
                    score=data.get("score"),
                    meta_data=data.get("metadata", {}),
                )
            )
        for cust_id, data in _SEED_CUSTOMERS.items():
            session.add(
                Customer(
                    id=cust_id,
                    organization_id=organization_id,
                    company_name=data["company_name"],
                    industry=data.get("industry"),
                    contract_value=data.get("contract_value"),
                    contact_name=data.get("contact_name"),
                    contact_email=data.get("contact_email"),
                    account_manager=data.get("account_manager"),
                    products=data.get("products", []),
                    meta_data=data.get("metadata", {}),
                )
            )
        # PostgreSQL enforces foreign keys: leads and customers must exist before deals.
        session.flush()
        for deal_id, data in _SEED_DEALS.items():
            session.add(
                Deal(
                    id=deal_id,
                    organization_id=organization_id,
                    name=data["name"],
                    stage=data.get("stage", "prospecting"),
                    value=data.get("value"),
                    currency=data.get("currency", "USD"),
                    lead_id=data.get("lead_id"),
                    customer_id=data.get("customer_id"),
                    probability=data.get("probability"),
                    close_date=data.get("close_date"),
                    meta_data=data.get("metadata", {}),
                )
            )
        for item in _SEED_INTERACTIONS:
            session.add(
                Interaction(
                    id=item["interaction_id"],
                    organization_id=organization_id,
                    type=item["type"],
                    subject=item.get("subject"),
                    notes=item.get("notes"),
                    occurred_at=item.get("occurred_at"),
                    lead_id=item.get("lead_id"),
                    customer_id=item.get("customer_id"),
                )
            )
