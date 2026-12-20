## Design Concept
This presentation operates in an Academic Learner posture, delivering a rigorous university-level engineering report with the requested "spectacular, polished" aesthetic. The design anchors on Edward Tufte for uncompromised data density and precise diagrammatic alignment, combined with Apple's presentation discipline for high-contrast, uncluttered staging. To avoid the tired tech cliché of glowing neon cyan nodes, the palette establishes a deep, credible "mineral tech" atmosphere. It contrasts a cool midnight foundation (`page-background`) with a warm, controlled brass accent (`accent`), satisfying the request for balanced cool and warm tones. To fulfill the explicit request for alternating dark and light backgrounds, the palette introduces an alternate cool-white background token with inverted text logic. The type relies on the Classic serif set, deploying Source Serif 4 for authoritative academic headings and Source Sans 3 for highly legible, exact quantitative data.

## Visual Language
- **Imagery**: Authentic charts (`figures/p4_ber_main.png`, `figures/p4_ber_spec.png`) and application screenshots (`docs/screenshots/01-overview.jpeg`, `02-studio.jpeg`) are used exactly as provided, mounted flat with no distortions or AI substitutions. The cover and closing use a high-quality, abstract wireless-signal rendering to establish the technical theme. All imagery adheres strictly to a cool-tone photographic discipline, allowing the warm brass accent to pop entirely through data and UI highlights.
- **Containers**: Card-based. 4px corner radius for all cards, panels, and framed images to maintain a precise, engineered edge. 1px subtle stroke boundary, no drop shadows. Accent bars are placed uniformly at the top edge of cards. Parallel cards on a slide share a uniform surface fill. Framed images receive no stroke beyond the layout's boundary.
- **Icons**: Solid, minimalist, used exclusively to anchor list items or diagram nodes; strictly monochrome (primary or text color) to avoid visual noise.
- **Dataviz**: Minimalist table style with horizontal 1px dividers only. Chart series strictly map to the provided authentic PNGs; any supplementary native dataviz uses the primary cool slate for the baseline and the warm brass accent for the proposed AxisNet focal series. 
- **Motif**: A crisp 2px horizontal rule in the warm accent color, positioned exactly 16px below the page heading on every slide to anchor the typography.

## Layout Directives
- **Global**: 40px margins on all sides. Page numbers in the bottom right corner (14px, secondary-text). Left-align all body text and headings; center alignment is reserved strictly for full-bleed cover/closing overlays. Group text and diagrams with clear visual boundaries; wrap lists to parallel columns if extending beyond 6 lines. To honor the user's request, alternate slides between `page-background` (dark, odd slides) and `page-background-alt` (light, even slides), swapping `body-text` and `body-text-alt` respectively.
- **Cover**: Title, course label subtitle, author list with IDs, and repository URL overlaid cleanly on the abstract wireless scrim. No body text.
- **Table of Contents**: Not present in this outline.
- **Section Dividers**: Not present in this outline.
- **Closing**: Echo the cover's abstract wireless scrim, framing the three findings, limitations, and next steps in a clean centered grid.
- **Slide map**:

| id | pattern | image layout | cutouts | density |
|---|---|---|---|---|
| cover | Title, course info, authors, and URL over hero | cover-full-bleed-scrim(abstract wireless signal with waves) | none | low |
| problem | Three-stage NOMA problem explanation | inset-narrow@left(radio waves causing interference) | none | medium |
| system_model | Equations, user cards, and signal-flow diagram | none | none | medium |
| detectors | Seven distinct detector roles compared | strip-side@left(server rack or computing hardware) | none | high |
| axisnet | Architecture choices and four-stage diagram | none | none | medium |
| methodology | Protocol blocks and reproducibility controls | inset-narrow@right(laboratory test equipment) | none | high |
| headline_results | KPI comparison alongside main BER chart | side@left(figures/p4_ber_main.png chart) | none | medium |
| power_split | Metric comparison and geometric threshold callout | side@right(figures/p4_ber_spec.png chart) | none | medium |
| laboratory | Application capabilities alongside UI screenshots | pair(docs/screenshots/01-overview.jpeg and 02-studio.jpeg interfaces) | none | medium |
| conclusion | Findings, limitations, and next steps | full-bleed-center(abstract wireless signal fading) | none | high |

## Design Tokens
- **Colors**:

| token | hex | usage |
|---|---|---|
| primary | #3B6B8A | Cool slate blue for active elements, key terms, and baseline data series |
| body-text | #F0EBE0 | Primary body and heading text for dark backgrounds |
| body-text-alt | #0E1624 | Primary body and heading text when using the alternate light background |
| secondary-text | #8C9BAB | Captions, metadata, and placeholder text |
| page-background | #0E1624 | Deep midnight cool base for odd-numbered slides |
| page-background-alt | #F4F7F6 | Cool white base for even-numbered slides (to fulfill alternating request) |
| card-surface | #1C2433 | Solid container background (dark mode); use #E6EBEF for light mode panels |
| divider | #2A3645 | Subtle line separations and 1px card borders |
| accent | #D9AC5E | Warm brass for AxisNet focal data, motif lines, and critical callouts |
| chart-1 | #3B6B8A | chart data series only — never card fills, icons, or non-chart borders |
| chart-2 | #8C9BAB | chart data series only — never card fills, icons, or non-chart borders |

- **Text roles**:

| role | family | size (px) | weight | color | applies_to |
|---|---|---|---|---|---|
| display | Source Serif 4 | 64 | 700 | body-text | Cover title |
| heading | Source Serif 4 | 36-42 | 700 | body-text | Slide titles |
| body | Source Sans 3 | 20-22 | 400 | body-text | Paragraphs, lists, and standard text |
| data | Source Sans 3 | 20-24 | 400 | accent | Equations, KPIs, and precise numerical claims |
| caption | Source Sans 3 | 14-16 | 400 | secondary-text | Author details, URLs, and source citations |
| code | JetBrains Mono | 16-18 | 400 | primary | Repository references or monospaced parameters |

## Guardrails
- **Forbidden**: No neon blue/cyan gradients or generic "AI glowing brain" stock photos.
- **Forbidden**: Do not resize, crop, or apply transparency/shadows to the authentic user-provided PNG/JPEG assets.
- **Forbidden**: Do not use dark backgrounds for dense high-text slides unless specifically alternating per the user's explicit rule; ensure inverted contrast holds up.
- **Forbidden**: Do not approximate equations; render math exactingly with consistent spacing.
- **Size floors**: body ≥20px, caption ≥14px, chart labels (if native) ≥16px.

## Color contrast
Checked by the slides add-on against the Colors table (WCAG contrast: text under 24 px — under 19 px at font-weight 700+ — needs 4.5:1; larger text and meaningful graphics need 3:1).
Text under 24 px uses only colors whose row says "any text" or the listed smaller-text variant (the -text rows added to the Colors table); card titles, subheads and labels under 24 px count as smaller text unless their font-weight is 700+. Keep the original accent hex for fills, lines, charts and large numerals. Text on a card, tag or icon tile filled with one of these colors uses the token its row gives "as a fill" — never another accent.

| token | hex | lowest contrast on the deck's backgrounds | text use |
|---|---|---|---|
| primary | #3B6B8A | 5.32:1 on page-background-alt | any text; as a fill, text on it: page-background-alt (5.32:1) |
| body-text | #F0EBE0 | 13.08:1 on card-surface | any text |
| body-text-alt | #0E1624 | 16.81:1 on page-background-alt | any text; on card-surface 1.16:1 keep text ≥ 24 px or switch to a darker/lighter token |
| secondary-text | #8C9BAB | 5.47:1 on card-surface | any text |
| accent | #D9AC5E | 7.41:1 on card-surface | any text; as a fill, text on it: body-text-alt (8.63:1) |
| chart-1 | #3B6B8A | 5.32:1 on page-background-alt | any text; as a fill, text on it: page-background-alt (5.32:1) |
| chart-2 | #8C9BAB | 5.47:1 on card-surface | any text; as a fill, text on it: body-text-alt (6.37:1) |

## Image frames
Before writing a page with frames, follow visuals/generation.md relative to the Slides SKILL.md and obtain its assets. Use the listed coordinates (px, x and y from the top left) only on the 1280×720 reference canvas. On any other canvas, reflow all frames, text boxes and panels within the actual page bounds, keeping each listed aspect_ratio. Generate one image per frame with exactly the listed aspect_ratio and place each image in its own frame (cover-fit); never reuse one image for several frames. Text boxes are where the layout expects the page text; when a layout lists no title box, the page title goes at the top of its first text box, in the same column — page titles and source notes never run across an image frame. Overlay rows put text on the image: ask the image prompt to keep that text box calm and the subject elsewhere, then look at the generated image before writing the page and move the text block only where the final crop fits the whole group and padding. Check the backing through the last wrapped line. On an overlay cover, keep that block vertically balanced wherever it goes — about equal room above and below it on its side (the full canvas height, or the calm band it moved into) and at least 60 px from the top and bottom edges. A scrim, fade or panel under that text takes its color from the area it covers — on a dark area the palette color closest to that area's hue (or the darkest text color) at about 0.7 opacity with white text, on a light area the page background color at about 0.8 with the darkest text color — never a color the image does not have.
A text box given as w×h is available space beside the image, not a fill target. Estimate at the Text role sizes; keep each heading with its lines and each note with its group, about one line apart. Center the stack in the usable box unless intentional whitespace is specified. Leave spare space around it: do not add filler, force sizes up or pin a note to the bottom.

| id | layout | image frame(s): x, y, w×h → aspect_ratio | text box(es): x, y, w×h or width (lines) |
|---|---|---|---|
| cover | cover-full-bleed-scrim (overlay) | 0, 0, 1280×720 → 16:9 | 60, 232, 470 wide — title (at most 2 lines, never one word on a line), one subtitle line, one meta line |
| problem | inset-narrow@left | 60, 150, 340×510 → 2:3 | 60, 60, 1160 wide (title); 440, 150, 780×510 |
| detectors | strip-side@left | 0, 0, 180×720 → 1:4 | 240, 60, 900 wide (title) |
| methodology | inset-narrow@right | 880, 150, 340×510 → 2:3 | 60, 60, 1160 wide (title); 60, 150, 780×510 |
| headline_results | side@left | 0, 0, 480×720 → 2:3 | 540, 120, 680×544 |
| power_split | side@right | 800, 0, 480×720 → 2:3 | 60, 120, 680×544 |
| laboratory | pair | 150, 136, 400×500 → 4:5; 730, 136, 400×500 → 4:5 | 380, 56, 520 wide (title); 250, 656, 200 wide (title); 830, 656, 200 wide (title) |
| conclusion | full-bleed-center (overlay) | 0, 0, 1280×720 → 16:9 | 140, 120, 1000 wide (3 lines) |
