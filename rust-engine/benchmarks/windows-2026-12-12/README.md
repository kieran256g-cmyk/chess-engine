# Windows chess benchmark checkpoint, 12 December 2026

Completed games, configs and analysis for the full book-off gauntlet, the
matched book-on retest, model ablations and NNUE recheck. Full-book-off was
1,200 games at 10+0.1 (Ordo 2,106 Elo). Matched book-on used a 240-game,
opening-specific sample; see its paired analysis. The running model tournament
is not final and its partial results are not included.

The launchers are snapshots from the original Windows Gauntlet workspace.
Their expected relative layout is described in Gauntlet and SPRT - Start Here.txt.
Python benchmark scripts expect Python 3.13 and chess 1.11.2 (python-chess import
chess), with the same original workspace layout. Some captured manifests record
absolute local paths for provenance; they are not portable engine defaults.
The opening suite comes from official Stockfish books (source pinned in roster.json);
the extension was computed offline for those test starts. No third-party
executables, dependency caches, downloaded archives or build products are tracked.
The added learned weights are optional and do not modify the default configuration.
