import sqlite3
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_DIR = ROOT_DIR / "data" / "spider" / "database"

def seed_custom_databases():
    print("Seeding sample rows into custom evaluation databases...")

    # 1. concert_singer
    db1 = DB_DIR / "concert_singer" / "concert_singer.sqlite"
    if db1.exists():
        conn = sqlite3.connect(db1)
        cur = conn.cursor()
        cur.executescript("""
        DELETE FROM stadium;
        DELETE FROM singer;
        DELETE FROM concert;
        DELETE FROM singer_in_concert;

        INSERT INTO stadium VALUES (1, 'London', 'Wembley', 90000, 90000, 50000, 75000);
        INSERT INTO stadium VALUES (2, 'Paris', 'Stade de France', 80000, 80000, 40000, 60000);
        INSERT INTO stadium VALUES (3, 'Tokyo', 'Tokyo Dome', 45000, 45000, 20000, 35000);

        INSERT INTO singer VALUES (1, 'Adele', 'UK', 'Hello', '2015', 32, 'F');
        INSERT INTO singer VALUES (2, 'Ed Sheeran', 'UK', 'Shape of You', '2017', 29, 'M');
        INSERT INTO singer VALUES (3, 'Taylor Swift', 'USA', 'Shake It Off', '2014', 30, 'F');
        INSERT INTO singer VALUES (4, 'Justin Bieber', 'Canada', 'Sorry', '2015', 26, 'M');

        INSERT INTO concert VALUES (1, 'World Tour 2012', 'Pop', '1', '2012');
        INSERT INTO concert VALUES (2, 'Divide Tour', 'Acoustic', '2', '2017');
        INSERT INTO concert VALUES (3, 'Stadium Fest', 'Rock', '3', '2008');

        INSERT INTO singer_in_concert VALUES (1, '1');
        INSERT INTO singer_in_concert VALUES (2, '2');
        INSERT INTO singer_in_concert VALUES (3, '3');
        """)
        conn.commit()
        conn.close()
        print("  ✓ Seeded concert_singer")

    # 2. flight_2
    db2 = DB_DIR / "flight_2" / "flight_2.sqlite"
    if db2.exists():
        conn = sqlite3.connect(db2)
        cur = conn.cursor()
        cur.executescript("""
        DELETE FROM airlines;
        DELETE FROM airports;
        DELETE FROM flights;

        INSERT INTO airlines VALUES (1, 'Delta Air Lines', 'DAL', 'USA');
        INSERT INTO airlines VALUES (2, 'United Airlines', 'UAL', 'USA');
        INSERT INTO airlines VALUES (3, 'British Airways', 'BAW', 'UK');

        INSERT INTO airports VALUES ('New York', 'JFK', 'John F Kennedy Intl', 'USA', 'US');
        INSERT INTO airports VALUES ('Los Angeles', 'LAX', 'Los Angeles Intl', 'USA', 'US');
        INSERT INTO airports VALUES ('London', 'LHR', 'Heathrow', 'UK', 'UK');

        INSERT INTO flights VALUES (1, 101, 'JFK', 'LAX');
        INSERT INTO flights VALUES (2, 102, 'JFK', 'LHR');
        INSERT INTO flights VALUES (3, 103, 'JFK', 'LAX');
        INSERT INTO flights VALUES (4, 104, 'JFK', 'LHR');
        INSERT INTO flights VALUES (5, 201, 'LAX', 'JFK');
        """)
        conn.commit()
        conn.close()
        print("  ✓ Seeded flight_2")

    # 3. pets_1
    db3 = DB_DIR / "pets_1" / "pets_1.sqlite"
    if db3.exists():
        conn = sqlite3.connect(db3)
        cur = conn.cursor()
        cur.executescript("""
        DELETE FROM student;
        DELETE FROM has_pet;
        DELETE FROM pets;

        INSERT INTO student VALUES (1, 'Smith', 'John', 22, 'M', 101, 1, 'NYC');
        INSERT INTO student VALUES (2, 'Doe', 'Jane', 24, 'F', 101, 1, 'LA');
        INSERT INTO student VALUES (3, 'Brown', 'Charlie', 19, 'M', 102, 2, 'CHI');

        INSERT INTO has_pet VALUES (1, 10);
        INSERT INTO has_pet VALUES (1, 11);
        INSERT INTO has_pet VALUES (2, 12);

        INSERT INTO pets VALUES (10, 'Dog', 3, 12.5);
        INSERT INTO pets VALUES (11, 'Cat', 2, 4.0);
        INSERT INTO pets VALUES (12, 'Parrot', 5, 0.5);
        """)
        conn.commit()
        conn.close()
        print("  ✓ Seeded pets_1")

    # 4. wta_1
    db4 = DB_DIR / "wta_1" / "wta_1.sqlite"
    if db4.exists():
        conn = sqlite3.connect(db4)
        cur = conn.cursor()
        cur.executescript("""
        DELETE FROM players;
        DELETE FROM matches;

        INSERT INTO players (player_id, first_name, last_name, hand, birth_date, country_code) VALUES (1, 'Serena', 'Williams', 'R', '19810926', 'USA');
        INSERT INTO players (player_id, first_name, last_name, hand, birth_date, country_code) VALUES (2, 'Naomi', 'Osaka', 'R', '19971016', 'JPN');
        INSERT INTO players (player_id, first_name, last_name, hand, birth_date, country_code) VALUES (3, 'Simona', 'Halep', 'R', '19910927', 'ROU');

        INSERT INTO matches (tourney_id, tourney_name, tourney_date, winner_id, loser_id, score) VALUES ('WTA2020-01', 'US Open', '2020-09-01', 1, 2, '6-4 6-3');
        INSERT INTO matches (tourney_id, tourney_name, tourney_date, winner_id, loser_id, score) VALUES ('WTA2020-02', 'US Open', '2020-09-03', 1, 3, '6-2 6-4');
        INSERT INTO matches (tourney_id, tourney_name, tourney_date, winner_id, loser_id, score) VALUES ('WTA2020-03', 'Australian Open', '2020-01-20', 2, 3, '6-1 6-2');
        """)
        conn.commit()
        conn.close()
        print("  ✓ Seeded wta_1")

    # 5. battle_death
    db5 = DB_DIR / "battle_death" / "battle_death.sqlite"
    if db5.exists():
        conn = sqlite3.connect(db5)
        cur = conn.cursor()
        cur.executescript("""
        DELETE FROM battle;
        DELETE FROM death;

        INSERT INTO battle VALUES (1, 'Adrianople', '1205', 'Tzar Kaloyan', 'Baldwin I', 'Victory');
        INSERT INTO battle VALUES (2, 'Klokotnitsa', '1230', 'Ivan Asen II', 'Theodore', 'Victory');
        INSERT INTO battle VALUES (600, 'Shipka Pass', '1877', 'General Gurko', 'Suleiman', 'Victory');

        INSERT INTO death (id, note, caused_by_ship_id, killed) VALUES (1, 'Killed in action', 10, 600);
        INSERT INTO death (id, note, caused_by_ship_id, killed) VALUES (600, 'Heavy casualties', 12, 800);
        """)
        conn.commit()
        conn.close()
        print("  ✓ Seeded battle_death")

    print("All sample rows successfully seeded!")

if __name__ == "__main__":
    seed_custom_databases()
