# Earth Online

A player should be able to walk down a San Francisco street, turn toward
the Bay and take a screenshot that is hard to distinguish from a photograph.
The goal applies to the live game, including the views nobody picked in
advance. Judge a slower photo mode separately.

## A place you can recognize

Build San Francisco at 1:1 scale from open measurements and references.
Start with the world underfoot and around the player. A hill should have
the same shape under a shoe, a tyre and a tree. Standing on Twin Peaks,
you should still recognize the streets and rooftops you just left.

Light comes from the sun at the real place, date and time, the sky, lamps
and reflections. A room with no light reaching it stays dark. At arm’s
length, a wall should show its material and age. Across a park, you should
see the difference between a mown lawn and dry grass on an exposed slope.

Movement and sound should reinforce the same place. Pedestrians, vehicles
and signals should agree about who has the right of way. When you dive
beside a pier, its pilings should continue below the waterline and the
sounds of the waterfront should change with depth.

## A world you can edit while playing

Stay where you are and describe a change in a prompt. See the result in
the running world. Open a side panel with one key to adjust light, shadows
and other settings while you play. Only the affected work should update
in the background. Changing a shadow should never reload the whole city.

## From one city to many

Let local data, climate and street rules give each place its character.
Adding a city should reuse the engine. Launch time should depend on what
is nearby, and travel should stay continuous as new ground comes into view.

Keep the full frame under 10 ms at 1920 × 1080, including at hyper quality.
Measure the experience at the promised settings. Use the
[visual quality gate](Docs/VISUAL_QUALITY_GATE.md) for realism claims.

These are goals. See [current priorities](NOW.md) for active work and the
[contributor guide](AGENTS.md) for engineering rules. The notes on
[planetary scale](Docs/PLANET-SCALE-PLAN.md) and
[street geometry](Docs/STREET-CREATOR-PLAN.md) explain earlier design
options. Check them against the current code before relying on them.
