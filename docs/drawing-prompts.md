# Drawing prompts

These are the prompts that worked, in order, in one ChatGPT conversation. Attach four clean cutouts to the first one: face close-up, body front, side and back. Change the parts in `[brackets]`.

The prompts matter for the 3D step. **Arms away from the body, legs apart, no shadow, no ground line, empty space between the figures** are there because the 3D generator glues touching things together.

## 1. First sheet, to find the style

> Create an image: a character model sheet that turns me into a friendly, polished 3D animated-film cartoon character. These four photos are of me: my face with my correct hairstyle, and my body from the front, side and back. The hairstyle must come only from the first photo: [describe the hair: colour, length, shape]. Keep my likeness: [skin tone, face shape, eyebrows, eye colour, nose, lips]. Stylise gently: slightly larger head and eyes, smooth clean skin, simple clear shapes, [age and build]. Keep exactly the same clothes: [describe each piece, its colour and its print]. Show four full-body views side by side in this order: front, side profile, back, three-quarter. Same scale, one ground line, standing straight, arms held slightly away from the body, legs slightly apart, fingers visible, relaxed closed-mouth expression. Flat light grey background, even neutral light, no text, no props, no shadows, wide landscape image.

## 2. If it looks like a photo, or the wrong age

> Good pose, clothes and layout, keep those. But this looks like a photograph and too young. Redraw the same four views as a clearly stylised 3D animated-film cartoon character, obviously not a photo: simplified sculpted shapes, smooth matte skin, bigger expressive [colour] eyes with clear highlights, thick simple eyebrows, a soft rounded nose, hair as chunky sculpted locks [shaped as in my first photo]. Make him look [the right age], with my [most typical features], a slightly larger head than real life, and a faint friendly closed-mouth smile. Same clothes, no letters or logos anywhere on the sleeves or back. Same order: front, side profile, back, three-quarter. Leave clear empty space between the figures and no ground line.

## 3. One large front view -> `drawings/front-large.png`

Used for the shirt print and to lock the face and skin tone.

> Perfect style, keep this exact character. Now show only the front view, alone and large: tall portrait image, 1024x1536, perfectly front-on, whole body from the top of the hair to the toes, arms held further away from the body, legs slightly apart, all fingers separate and visible. Make the skin [a little lighter or darker] to match my real skin tone in my first photo, and make the face [what differs from the photo] like mine. Same hair, same clothes, bare feet. Flat light grey background, even light, no shadow, no text.

## 4. A-pose sheet -> `drawings/tee.png`

> Now make a new character model sheet of this exact character, same face, hair, skin and clothes as the large front view you just made. Four full-body views side by side: front, side profile, back, three-quarter. Standing in an A-pose: both arms straight and lifted about 45 degrees away from the body with a big clear gap between arms and torso, palms facing down, five separate straight fingers on each hand, legs apart with a clear gap. In the side profile the arm points towards the viewer. [T-shirt with colour and print, trousers with colour and stripe], bare feet. Same scale, wide landscape image, flat light grey background, even light, no ground line, no shadow, no text. Leave empty space between figures.

## 5. The same sheet with the hoodie -> `drawings/hoodie.png`

> Perfect. Now the exact same sheet, same character, same A-pose, same four views and same scale, but he also wears [a zip-up hoodie in this colour over the T-shirt: zipped closed to the upper chest, hood down behind the neck, two drawstrings, metal zip, kangaroo pockets, ribbed cuffs and hem, long sleeves to the wrists]. No logos or text. Hands fully visible. Same trousers, bare feet, light grey background, no shadow, no ground line.

## 6. Head close-up -> `drawings/head.png`

This one decides how sharp the face is. The head on a full-body sheet has far too few pixels.

> Great. Now a head-only close-up sheet of the same character without hoodie or shirt collar: only head and bare neck, four large views side by side: front, side profile facing right, back, three-quarter. Same face [typical features], relaxed closed mouth, same skin, same hair with chunky sculpted locks [shape]. Very sharp and detailed, same scale in all views, eyes level, wide landscape image, flat light grey background, even light, no shadow, no text, empty space between the heads.

## 7. Cap -> `drawings/cap.png`

Only the icon on the front is cut out of this drawing. The cap itself is built by code.

> Beautiful. Last one: only a baseball cap in the same polished cartoon style, sized for this character's head, no person. [Colour] cap, with a slightly curved brim, stitched panels, button on top, [a small icon] on the front, no text. Four large views side by side: front, side with the brim pointing right, back, three-quarter. Same scale, wide landscape image, flat light grey background, even light, no shadow, empty space between them.

## Before you go on

- The four figures stand in the order front, side facing right, back, three-quarter.
- White parts must differ from the background, or they get cut away. White trouser stripes vanished that way once.
- Show the person the drawings and ask if it looks like them. It is far cheaper to fix now than in 3D.
