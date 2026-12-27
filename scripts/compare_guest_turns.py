"""compare_guest_turns.py <log A> <log B>: where two runs with guest_turns_log first differ.

Reads what src/system/guest_turns_log.cpp writes. Says first which settings were not the same (then
the rest says little: another language reads other files), then whether a run left the fixed order by
itself (a turn taken from a stuck thread, a signal from a host thread), then the first frame whose
order of hand-overs differs, the first whose work differs, and the first check of guest memory that
differs, with the blocks. With guest_turns_log = 2 also the first hand-over that differs.
Exit code 0: the runs are the same as far as both go."""

import re
import sys
from itertools import zip_longest

# Each PC's or run's own, nothing of it reaches the game.
OWN = re.compile(r"guest_turns_(log|input)|log_|input_script|discord_|portal_menu_|vsync$|present_effect|present_dither|"
                 r"anisotropic_|audio_mute|bind_|draw_resolution_scale_threshold|fullscreen|mnk_mode|guide_button")
REASONS = "none wait delay yield spin poll lock suspend end frame time lent outside".split()


def read(path):
    """The frames, the memory checks, each frame's hand-overs and the settings (None: an older log)."""
    frames, checks, moves, handed, check, setup = {}, {}, {}, [], None, None
    with open(path, encoding="ascii", errors="replace") as f:
        if f.readline().split() != ["guest_turns", "1"]:
            sys.exit(f"{path}: not a guest_turns log")
        for line in f:
            if not line.endswith("\n"):
                break  # cut off when the run ended
            kind, *w = line.split()
            if kind == "C":
                setup = setup or {}
                setup[w[0]] = " ".join(w[1:])
            elif kind == "H":
                handed.append(tuple(w))
            elif kind == "F":
                n = int(w[0])
                frames[n] = dict(time=int(w[1]), order=w[2], work=w[3], handovers=int(w[4]),
                                 polls=int(w[5]), lent=int(w[6]), drains=int(w[7]),
                                 outside=int(w[8]), ms=float(w[10]))
                if handed:
                    moves[n], handed = handed, []
            elif kind == "M":
                check = checks[int(w[0])] = dict(hash=w[2], blocks={})
            elif kind == "B":
                check["blocks"][w[0]] = w[1]
    return frames, checks, moves, setup


def other_settings(a, b):
    if a is None or b is None:
        return ["not known, a log has no settings (an older SDK): were language, window and scene the same?"]
    lines = []
    for name in sorted(a.keys() | b.keys()):
        x, y = a.get(name, "(default)"), b.get(name, "(default)")
        if x != y and not OWN.match(name) and "<path>" not in (x, y):
            lines.append(f"{name} is {x} in A, {y} in B")
    return lines


def first(a, b, differs):
    return next((n for n in sorted(a.keys() & b.keys()) if differs(a[n], b[n])), None)


def show(handover):
    if not handover:
        return "nothing"
    thread, reason, time = handover
    return (f"thread {thread} at {int(time) / 50000:.3f} ms, "
            f"the one before gave up: {REASONS[int(reason)]}")


def verdict(at, count, what):
    return f"{'the same' if at is None else f'differs from frame {at}'} ({count} {what})"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    logs = [read(p) for p in sys.argv[1:]]
    (fa, ma, ha, sa), (fb, mb, hb, sb) = logs
    for text in other_settings(sa, sb):
        print("OTHER SETTINGS:", text)
    if not fa or not fb:
        sys.exit("a log without a frame")
    for name, (frames, *_) in zip("AB", logs):
        last = frames[max(frames)]
        ms = sorted(f["ms"] for f in frames.values())
        print(f"{name}: {len(frames)} frames, {last['handovers'] / len(frames):.1f} hand-overs and "
              f"{last['drains'] / len(frames):.1f} GPU drains a frame, median "
              f"{ms[len(ms) // 2]:.1f} ms a frame, longest {ms[-1]:.0f} ms")
        for key, text in (("lent", "a turn was taken from a stuck thread"),
                          ("outside", "a host thread signalled without a turn")):
            at = next((n for n in sorted(frames) if frames[n][key]), None)
            if at is not None:
                print(f"   {text}: {last[key]} times, first by frame {at}")

    order = first(fa, fb, lambda x, y: (x["order"], x["time"]) != (y["order"], y["time"]))
    work = first(fa, fb, lambda x, y: x["work"] != y["work"])
    memory = first(ma, mb, lambda x, y: x["hash"] != y["hash"])
    both = len(fa.keys() & fb.keys())
    print("order of hand-overs:", verdict(order, both, "frames"))
    print("work only:          ", verdict(work, both, "frames"))
    print("guest memory:       ", verdict(memory, len(ma.keys() & mb.keys()), "checks"))
    if order in ha and order in hb:
        for i, (x, y) in enumerate(zip_longest(ha[order], hb[order])):
            if x != y:
                print(f"first other hand-over, number {i + 1} of frame {order}:")
                print(f"  A {show(x)}")
                print(f"  B {show(y)}")
                break
    if memory is not None:
        # The blocks as they were at that check: each has the last hash written for it.
        states = []
        for checks in (ma, mb):
            blocks = {}
            for n in sorted(checks):
                if n <= memory:
                    blocks.update(checks[n]["blocks"])
            states.append(blocks)
        a, b = states
        other = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        print(f"{len(other)} blocks of 64 KB differ there: {' '.join(other[:40])}"
              f"{' ...' if len(other) > 40 else ''}")
    sys.exit(0 if order is None and memory is None else 1)


main()
