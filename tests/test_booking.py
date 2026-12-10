from datetime import date, time

from sqlalchemy import func, select

from app.db.models import Booking
from tests.fakes import analysis, build_harness

FULL = {
    "name": "Ravi Sharma",
    "email": "ravi@mail.com",
    "interview_date": "2026-12-14",
    "interview_time": "15:00",
}


def count_bookings(h) -> int:  # type: ignore[no-untyped-def]
    return int(h.session.scalar(select(func.count()).select_from(Booking)) or 0)


def test_complete_booking_in_one_message() -> None:
    h = build_harness(analyses=[analysis("booking", **FULL)])
    turn = h.chat.reply("s1", "Book me an interview")

    assert turn.intent == "booking"
    assert turn.booking_id is not None
    saved = h.session.scalars(select(Booking)).one()
    assert (saved.name, saved.email) == ("Ravi Sharma", "ravi@mail.com")
    assert saved.interview_date == date(2026, 12, 14)
    assert saved.interview_time == time(15, 0)
    assert h.booking_state.get("s1") is None  # draft cleared


def test_details_collected_over_several_messages() -> None:
    h = build_harness(
        analyses=[
            analysis("booking", name="Ravi", email="ravi@mail.com"),
            analysis("booking", interview_date="2026-12-14", interview_time="15:00"),
        ]
    )
    first = h.chat.reply("s1", "I'm Ravi, ravi@mail.com, book an interview")
    assert first.booking_id is None
    assert "date" in first.answer and "time" in first.answer
    draft = h.booking_state.get("s1")
    assert draft is not None and draft.name == "Ravi"
    assert count_bookings(h) == 0

    second = h.chat.reply("s1", "Monday 3pm")
    assert second.booking_id is not None
    assert count_bookings(h) == 1


def test_invalid_email_is_rejected_and_not_stored() -> None:
    h = build_harness(analyses=[analysis("booking", name="Ravi", email="not-an-email")])
    turn = h.chat.reply("s1", "book, I'm Ravi, not-an-email")
    assert "not a valid email" in turn.answer
    draft = h.booking_state.get("s1")
    assert draft is not None and draft.email is None and draft.name == "Ravi"


def test_past_date_is_rejected() -> None:
    h = build_harness(analyses=[analysis("booking", **{**FULL, "interview_date": "2026-12-01"})])
    turn = h.chat.reply("s1", "book it")
    assert "in the past" in turn.answer
    assert turn.booking_id is None
    assert count_bookings(h) == 0


def test_time_outside_business_hours_is_rejected() -> None:
    h = build_harness(analyses=[analysis("booking", **{**FULL, "interview_time": "22:00"})])
    turn = h.chat.reply("s1", "book it")
    assert "between 09:00 and 17:00" in turn.answer
    assert count_bookings(h) == 0


def test_cancel_clears_the_draft() -> None:
    h = build_harness(
        analyses=[analysis("booking", name="Ravi"), analysis("cancel_booking")]
    )
    h.chat.reply("s1", "book an interview, I'm Ravi")
    assert h.booking_state.get("s1") is not None
    turn = h.chat.reply("s1", "cancel booking")
    assert "cancelled" in turn.answer
    assert h.booking_state.get("s1") is None


def test_same_slot_cannot_be_booked_twice() -> None:
    h = build_harness(
        analyses=[
            analysis("booking", **FULL),
            analysis("booking", **{**FULL, "name": "Anita Rai", "email": "anita@mail.com"}),
        ]
    )
    h.chat.reply("s1", "book it")
    second = h.chat.reply("s2", "book it too")
    assert "already booked" in second.answer
    assert second.booking_id is None
    assert count_bookings(h) == 1


def test_question_during_booking_keeps_the_draft() -> None:
    h = build_harness(
        analyses=[analysis("booking", name="Ravi"), analysis("question")]
    )
    h.chat.reply("s1", "book an interview, I'm Ravi")
    turn = h.chat.reply("s1", "What is the refund policy?")

    assert turn.intent == "question"
    assert turn.sources  # answered from the documents
    assert "still in progress" in turn.answer
    assert h.booking_state.get("s1") is not None


def test_analysis_prompt_contains_todays_date() -> None:
    h = build_harness()
    h.chat.reply("s1", "hello")
    assert "Thursday, 2026-12-10" in h.llm.structured_prompts[0]