# Surface-entry controls

The six one-dimensional tests passed. All 26 specimen runs accounted for mass from zero initial inventory. The coarser of the two grid comparisons failed for both orientations in forward lattice concentration (5.78 and 5.77 percent). Comparing ell/16 to ell/32 instead gave discrepancies below 2.76 percent in the three outputs for all three access rules. Do not equate this single finer comparison with an asymptotic error estimate.

On ell/32, extending access to the 0.5 contour raised total uptake by 0.225–0.226 percent but mean forward occupancy by 47.15–47.40 percent relative to the original slit. At 0.9 the occupancy contrast was 5.91–6.83 percent, close to the screening tolerance. Compressing four cycles to one second on ell/16 suppressed mean occupancy by about 76 percent. Stretching just the first cycle over the correct time produced small endpoint differences here. That does not establish accuracy on a growing crack or under feedback. V2I and V2J differ in storage, flux, domain, transfer and geometry treatment. The difference cannot all be attributed to initial mass.

With the same files as V2I plus matplotlib, use a clean j2run folder for regeneration. Existing cases with a JSON file are skipped. The check command reads both i2run and j2run under the root.

    mkdir j2run check_j
    python pathwork/v2j/surface.py . j2run half
    for side in up down; do
      for set in primary fine; do python pathwork/v2j/surface.py . j2run "$side" "$set"; done
    done
    python pathwork/v2j/check.py . check_j

Only the location of the matplotlib import was moved after the runs to allow use of the grid and flux functions in the locked solver environment. No equations changed. The suffix hz10 denotes 1 Hz and hz1 denotes 0.1 Hz. Entry is the projected additional length in micrometres. Exchange is signed and positive into the half specimen.
