"""Response model for bookings."""

from datetime import date, datetime, time

from pydantic import BaseModel, ConfigDict


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    interview_date: date
    interview_time: time
    created_at: datetime