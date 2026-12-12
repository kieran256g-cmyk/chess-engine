# Upper Stockfish ladder and loss review

This extension uses Stockfish 19 with opposing nominal strength settings
2550, 2750, 2950 and 3190. Each build played six completed games per setting
on shared, colour-swapped openings. Both players used fixed depth 6 and no
clock, and games had no move cap. The handicap times and selection rule are
not calibrated for this fixed-depth experiment; these are benchmark indices
and cannot be interpreted as FIDE or online Elo.

| Nominal Stockfish setting | Native deeper-search W/D/L | Pre-pruning neural W/D/L |
|---|---|---|
| 2550 | 3/1/2 | 2/4/0 |
| 2750 | 1/2/3 | 1/2/3 |
| 2950 | 2/1/3 | 0/2/4 |
| 3190 | 0/1/5 | 1/0/5 |

Pooling both the lower and upper ladders (48 completed games each), the fitted
index is **2590** for native deeper search (rough opening-cluster interval
2426–2764) and **2523** for pre-pruning neural (2369–2669). The ranges overlap.
The lower and upper samples fit different indices when considered alone;
do not treat the fitted numbers as an exact rating or compare them to the
28 ms experiment. Stockfish's weakening varies its selected move and a
six-game rung is small.

In a separate eight-game reference against Stockfish with the strength
limiter off, native scored 1 win, 5 draws and 2 losses. Both players still
searched only depth 6. This is not a result against unrestricted-depth
Stockfish, and that reference is excluded from the Elo fit.

## The original single loss

Native was Black against the nominal 1850 opponent in the Four Knights.
It had a winning alternative at move 27, then decided the game against
itself with 29...Bc6? instead of 29...Bd4. Stockfish 19 at 550k nodes
scored −5.66 for White after ...Bd4 and +4.75 after ...Bc6. Moving the bishop
off c5 with ...Bd4 leaves the queen the ...Qc5 counterattack if White tries
Qh5. Black lost to the h-file attack and 40.Rh7#. The annotated PGN includes
earlier missed chances. Depth 8 alone still missed ...Bd4. Turning off the
root probe or cutoff ordering individually found ...Bd4 at depth 6 in this
position (not at depth 8); turning off late-move reductions found it at
depth 8. The effects vary by depth: more depth is not a universal repair.

## Why deeper-search lost the direct fixed-depth match

The 4-win, 13-draw, 7-loss deeper build's seven losses were scanned and
replayed at the key positions. At depth 6, adding the narrow root probe
alone changed 31...Bd4 (Stockfish +0.24 from Black's perspective) to
31...Rxf3? (−2.99). This is a reproducible regression from the root-probe
setting in one case, not a claim about every loss. Adding cutoff ordering
alone improved one other chosen move in an already worse position.
Five of the seven key mistakes were shared by all tested depth-six
variants. Both variants avoided 7...Nxd5 at depth 8, but both still
chose the bad 28.d5 in another game. The small match doesn't establish
a definitive rating gap or prove that pruning caused all its losses.
