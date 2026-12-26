# What we learned

This skill was tested by letting AI agents build invented characters alone, then having a separate judge compare the results without knowing which was which. After each round the agent studied its own work, and only lessons that help every character went back into the skill.

## About the work

1. **The builder is too kind.** Two agents in a row called their work finished with flaws in plain sight. Asked to look again as if a stranger had made it, both found nearly all of them. So a stranger's inspection is now a fixed step.
2. **Put the drawing next to the model.** Alone, almost everything looks fine.
3. **After a fix, look at the whole area again.** One fix often causes the next flaw beside it.
4. **Find the step that caused a flaw before editing.** Guessing cost three rebuilds where one look was enough.
5. **Measure what pictures hide.** Feet under the floor, snapping hands, loops that did not close and a crouched walk all passed the eye. `quality.py` finds them.
6. **Generated 3D shapes are only a guide.** Head and hair come from them. Hands, feet, clothes, teeth and lids are built by code.
7. **Numbers in the code were fitted to one body.** If something is slightly off, tie it to a measured point instead of nudging it.
8. **After changing shared code, compare close-ups of a finished character.** A fix that was right for one face smeared the eye of another.

## About testing an agent

- Never hand over a list of flaws. Give tools that show where to look, and let the agent find what is wrong.
- Test with a character the agent has never seen, or the notes give away the answers.
- Let somebody judge who does not know what is being tested.

## Still weak

- Shoulders fold in when the arms go up, and the hoodie stretches there.
- Teeth look like one white piece, with small gaps at the mouth corners.
- Trouser ends have no ribbed cuffs and can look ragged on a new body.
- The hoodie can bulge at the belly.
- One picture of the compare sheet can face the other way than the drawing.

The concrete fixes are in [problems.md](problems.md).
