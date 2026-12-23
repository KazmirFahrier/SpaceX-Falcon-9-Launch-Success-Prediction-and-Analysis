# Data notes

The study uses one processed table of 90 Falcon 9 launches from June 2010 to November 2020. These
are the points to know before reading a result.

## The label

`Class` is 1 for a controlled landing and 0 for everything else.

| Outcome | Meaning | Class | Launches |
| --- | --- | ---: | ---: |
| True ASDS | Landed on a drone ship | 1 | 41 |
| True RTLS | Landed at the launch site | 1 | 14 |
| True Ocean | Controlled descent into the water | 1 | 5 |
| None None | No landing attempt | 0 | 19 |
| False ASDS | Missed or crashed on a drone ship | 0 | 6 |
| False Ocean | Failed descent into the water | 0 | 2 |
| False RTLS | Failed return to the launch site | 0 | 1 |
| None ASDS | Lost before the landing | 0 | 2 |

So 19 of the 30 zeros are not failures. Controlled water landings count as 1 although those
boosters were not recovered.

The two launches marked `None ASDS` are flight 16, which broke up in flight, and flight 25, which
was destroyed on the pad while it was prepared for a test, so it never launched.

## Columns that give away the outcome

`src/spacex_falcon/features.py` names four columns that no model may use, and a test checks it.

1. `Class` and `Outcome` are the answer.
2. `LandingPad` is empty for every launch without a landing attempt.
3. `ReusedCount` holds the booster's final number of reuses, recorded after the last launch. Among
   first flights, all 23 with a positive count are landings, against 8 of the 30 with a count of
   zero. Version 1.0.0 used it in the "All historical features" ablation.

## Columns that need care

1. `Flights` includes the launch itself. A new booster has the value 1, and `Reused` is true
   exactly when `Flights` is above 1.
2. `PayloadMass` is not known for flights 1, 30, 44, 73, and 83. The course filled those rows with
   the average of the column, 6,104.96 kg.
3. `FlightNumber` counts the launches in this table. It is not SpaceX's own launch number.
4. `Legs` and `GridFins` say what the booster carried. Of the 18 boosters with neither, 16 made no
   landing attempt and 2 failed a water landing. This is why they predict the label so well.

## The source file

The file is downloaded from the address in `src/spacex_falcon/data.py` and must match a pinned
SHA 256 digest, both after the download and each time the cached copy is read. If the address stops
working, set `SPACEX_DATA_CACHE` to a copy of the file, or pass its path to `load_launch_data`.
