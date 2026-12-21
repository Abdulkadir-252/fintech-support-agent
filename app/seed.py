"""Create the tables and load demo customers. Run: python -m app.seed"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import Base, SessionLocal, engine
from app.models import Account, Card, Customer, Transaction


def seed(db: Session) -> None:
    if db.scalar(select(Customer).limit(1)):
        return  # already seeded
    now = datetime.now(timezone.utc)

    ayse = Customer(full_name="Ayşe Demir", email="ayse@example.com")
    cash = Account(customer=ayse, kind="cash", currency="TRY", balance=Decimal("12450.75"))
    invest = Account(customer=ayse, kind="investment", currency="USD", balance=Decimal("3120.40"))
    Card(customer=ayse, last4="4821", status="active")
    db.add_all([ayse, cash, invest])
    db.add_all(
        [
            Transaction(account=cash, created_at=now - timedelta(hours=3), description="Migros Market", amount=Decimal("-842.30")),
            Transaction(account=cash, created_at=now - timedelta(days=1), description="Salary - Acme A.Ş.", amount=Decimal("45000.00")),
            Transaction(account=cash, created_at=now - timedelta(days=3), description="FAST transfer to Mehmet Y.", amount=Decimal("-2500.00"), status="pending"),
            Transaction(account=cash, created_at=now - timedelta(days=5), description="Online order - unknown merchant", amount=Decimal("-1999.99")),
            Transaction(account=invest, created_at=now - timedelta(days=2), description="Sold 4 shares AAPL", amount=Decimal("912.00")),
        ]
    )

    can = Customer(full_name="Can Yılmaz", email="can@example.com")
    can_cash = Account(customer=can, kind="cash", currency="TRY", balance=Decimal("530.10"))
    Card(customer=can, last4="7710", status="frozen")
    db.add_all([can, can_cash])
    db.add(Transaction(account=can_cash, created_at=now - timedelta(days=1), description="Transfer failed - IBAN mismatch", amount=Decimal("-1000.00"), status="failed"))
    db.commit()


def init_db() -> None:
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)


if __name__ == "__main__":
    init_db()
    print("Database ready with demo customers 1 (Ayşe) and 2 (Can).")
