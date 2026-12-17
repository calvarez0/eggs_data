#!/usr/bin/env python3
"""Quick text summary of one egg-game session (events.jsonl).

Usage:
    python3 analyze_events.py path/to/events.jsonl [--csv parks.csv]

How the game works: the player visits 12 parks, one round each. Before playing
a park they open a preview of 6 sample eggs. Then they open the park's real eggs
one at a time (up to 6), choosing to keep one (and finish) or pass. The 6th egg
must be kept. A park is really "high" (eggs average 7.75 points out of 10) or
"low" (average 1.9). In half the parks the preview is misleading: it looks like
the opposite kind of park.

In the raw data: world = what the park really was, shown = what the preview
looked like, good/bad = high/low.

For charts and comparisons across players, see eggs_analysis.ipynb.
Standard library only.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict

LEVEL = {"good": "high", "bad": "low"}


def load_events(path):
    events = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"warning: skipping bad line {n}: {exc}", file=sys.stderr)
    return events


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else float("nan")


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def first(events, name):
    return next((e for e in events if e["event"] == name), None)


def build_parks(events):
    """One summary row per park (round)."""
    rounds = defaultdict(lambda: {"choices": []})
    for e in events:
        r = e.get("round")
        if r is None:
            continue
        rd = rounds[r]
        if e["event"] == "preview_view":
            rd["preview"] = LEVEL[e["shown"]]
            rd["park"] = LEVEL[e["world"]]
            rd["preview_eggs"] = e["values"]
        elif e["event"] == "decision":
            rd["choices"].append(e)
        elif e["event"] == "round_started":
            rd["start_ms"] = e["elapsedMs"]
        elif e["event"] == "round_complete":
            rd["end_ms"] = e["elapsedMs"]

    rows = []
    for r in sorted(rounds):
        rd = rounds[r]
        choices = rd["choices"]
        if not choices:
            continue
        last = choices[-1]
        points = [c["value"] for c in choices]
        times = [c["rtMs"] for c in choices if not c["forced"] and c["rtMs"] is not None]
        rows.append({
            "park": r,
            "preview_looked": rd.get("preview"),
            "park_really_was": rd.get("park"),
            "misleading": "yes" if rd.get("preview") != rd.get("park") else "",
            "preview_eggs": " ".join(map(str, rd.get("preview_eggs", []))),
            "points_of_eggs_opened": " ".join(map(str, points)),
            "eggs_opened": len(choices),
            "points_kept": last["value"],
            "had_to_keep_last": "yes" if last["forced"] else "",
            "kept_best_seen": "yes" if last["value"] == max(points) else "",
            "avg_decision_ms": round(mean(times)) if times else "",
            "seconds_in_park": round((rd["end_ms"] - rd["start_ms"]) / 1000, 1)
            if "end_ms" in rd and "start_ms" in rd else "",
        })
    return rows


def print_table(rows, cols):
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.rjust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).rjust(widths[c]) for c in cols))


def section(title):
    print(f"\n=== {title} ===")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", help="path to events.jsonl")
    ap.add_argument("--csv", help="optional path to save the per-park table")
    args = ap.parse_args()

    events = load_events(args.events)
    if not events:
        sys.exit("no events found")

    section("Session")
    created = first(events, "session_created") or events[0]
    done = first(events, "session_complete")
    print(f"started:          {created['timestamp']}")
    print(f"finished game:    {'yes' if done else 'no'}")
    if done:
        print(f"total points:     {done['total']}")
        print(f"total time:       {done['elapsedMs'] / 60000:.1f} min")
    print(f"left the tab:     {sum(e['event'] == 'visibility_changed' and bool(e.get('hidden')) for e in events)} time(s)")
    print(f"idle nudges:      {sum(e['event'] == 'idle_hint' for e in events)}")

    section("When each part of the game started (seconds)")
    for name, label in [("session_started", "intro story"), ("catalog_view", "egg points explained"),
                        ("tutorial_started", "practice"), ("park_started", "first park"),
                        ("session_complete", "game finished")]:
        e = first(events, name)
        if e:
            print(f"  {label:<22}{e['elapsedMs'] / 1000:8.1f}")
    answers = [e for e in events if e["event"] == "tutorial_answer"]
    if answers:
        print(f"  practice questions right: {sum(e['correct'] for e in answers)}/{len(answers)}")

    parks = build_parks(events)
    if not parks:
        print("\nno parks played")
        return

    section("Every park")
    print_table(parks, ["park", "preview_looked", "park_really_was", "misleading",
                        "points_of_eggs_opened", "points_kept", "had_to_keep_last", "kept_best_seen"])

    section("Did a misleading preview change what they did?")
    print("  Trusting the preview would mean: grabbing an early egg after a low-looking preview,")
    print("  and searching long after a high-looking one, whatever the park really was.\n")
    groups = defaultdict(list)
    for p in parks:
        groups[(p["preview_looked"], p["park_really_was"])].append(p)
    order = [("high", "high"), ("low", "low"), ("high", "low"), ("low", "high")]
    print(f"  {'preview looked':<16}{'park really was':<17}{'parks':>6}{'avg eggs opened':>17}{'avg points kept':>17}")
    for key in order:
        ps = groups.get(key)
        if not ps:
            continue
        print(f"  {key[0]:<16}{key[1]:<17}{len(ps):>6}"
              f"{mean(p['eggs_opened'] for p in ps):>17.1f}"
              f"{mean(p['points_kept'] for p in ps):>17.1f}"
              + ("   <- misleading" if key[0] != key[1] else ""))

    choices = [e for e in events if e["event"] == "decision" and not e["forced"]]
    section("How often they kept an egg, by its points (forced 6th-egg keeps not counted)")
    by_points = defaultdict(lambda: [0, 0])
    for c in choices:
        by_points[c["value"]][0] += c["response"] == "accept"
        by_points[c["value"]][1] += 1
    for v in sorted(by_points):
        kept, n = by_points[v]
        print(f"  {v:>2} points: kept {kept} of {n}  {'#' * kept}{'.' * (n - kept)}")

    section("Decision times (median, ms)")
    for resp, label in (("accept", "keep"), ("reject", "pass")):
        ts = [c["rtMs"] for c in choices if c["response"] == resp]
        if ts:
            print(f"  {label:<12}{median(ts):7.0f}   ({len(ts)} decisions)")
    print(f"  {'first egg':<12}{median(c['rtMs'] for c in choices if c['position'] == 1):7.0f}")
    print(f"  {'later eggs':<12}{median(c['rtMs'] for c in choices if c['position'] > 1):7.0f}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(parks[0]))
            w.writeheader()
            w.writerows(parks)
        print(f"\nsaved {len(parks)} parks to {args.csv}")


if __name__ == "__main__":
    main()
