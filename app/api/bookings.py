"""HTTP endpoints for viewing bookings."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Booking
from app.db.session import get_db
from app.schemas.bookings import BookingResponse

router = APIRouter(tags=["bookings"])


@router.get("/bookings", response_model=list[BookingResponse])
def list_bookings(db: Annotated[Session, Depends(get_db)]) -> list[Booking]:
    """List all saved interview bookings, newest first."""
    return list(db.scalars(select(Booking).order_by(Booking.created_at.desc())))