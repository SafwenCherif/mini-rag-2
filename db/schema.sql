-- Schéma relationnel : une ville a plusieurs hôtels, un hôtel a plusieurs réservations.
CREATE TABLE cities (
    city_id INTEGER PRIMARY KEY,
    name    TEXT NOT NULL UNIQUE,
    region  TEXT NOT NULL
);
CREATE TABLE hotels (
    hotel_id        INTEGER PRIMARY KEY,
    city_id         INTEGER NOT NULL REFERENCES cities(city_id),
    name            TEXT NOT NULL UNIQUE,
    stars           INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    price_per_night INTEGER NOT NULL,          -- dinars tunisiens (TND)
    rooms_available INTEGER NOT NULL
);
CREATE TABLE bookings (
    booking_id  INTEGER PRIMARY KEY,
    hotel_id    INTEGER NOT NULL REFERENCES hotels(hotel_id),
    guest_name  TEXT NOT NULL,
    nights      INTEGER NOT NULL,
    rooms       INTEGER NOT NULL,
    total_price INTEGER NOT NULL,              -- price_per_night * nights * rooms
    booked_on   TEXT NOT NULL                  -- AAAA-MM-JJ
);
